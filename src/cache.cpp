/* The cache on disk.
   SPDX-License-Identifier: MIT

   A file is written under another name first and then renamed, so that several
   processes can use the cache at once and never see half of a file.  */

#include "cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "err.h"
#include "host.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"

namespace fs = std::filesystem;

namespace yo {

namespace {

/* The oldest files go when all together are larger than this.  */
constexpr uintmax_t mostbytes = uintmax_t(512) << 20;

constexpr char magic[8] = {'Y', 'O', 'P', 'I', 0, 0, 0, 2};

/* What a file starts with.  */
struct Header {
    char magic[8];
    uint64_t size;
    uint64_t sum;
};

/* A file of the cache, for cleaning.  */
struct Entry {
    fs::path path;
    uintmax_t size;
    fs::file_time_type used;
};

uint64_t checksum(llvm::ArrayRef<char> data)
{
    return llvm::xxh3_64bits(llvm::StringRef(data.data(), data.size()));
}

/* Return the folder of the cache, and create it if it is missing.  The path is
   empty if there is none.  */
fs::path folder()
{
#ifdef _WIN32
    const char *home = getenv("USERPROFILE");
#else
    const char *home = getenv("HOME");
#endif
    const char *off = getenv("YOPI_CACHE");
    const char *own = getenv("YOPI_HOME");
    fs::path path;

    if (off && !strcmp(off, "0"))
        return {};

    if (own && *own)
        path = own;
    else if (home && fs::path(home).is_absolute())
        path = fs::path(home) / ".yopi";
    else
        return {};

    /* The files are code that will run, so nobody else may write them.
       std::filesystem cannot make a folder that is private from the start.  */
    if (llvm::sys::fs::create_directory(path.u8string(), true,
                                        llvm::sys::fs::owner_all) ||
        !isprivate(path))
        return {};

    return path;
}

/* Return what the file PATH contains, unless it is damaged.  */
std::optional<std::vector<char>> contents(const fs::path &path)
{
    auto file = llvm::MemoryBuffer::getFile(path.u8string(), false, false);
    Header head;

    if (!file || (*file)->getBufferSize() < sizeof head)
        return std::nullopt;

    llvm::ArrayRef<char> all((*file)->getBufferStart(),
                             (*file)->getBufferSize());
    llvm::ArrayRef<char> data = all.drop_front(sizeof head);
    memcpy(&head, all.data(), sizeof head);

    if (memcmp(head.magic, magic, sizeof magic) || head.size != data.size() ||
        head.sum != checksum(data))
        return std::nullopt;

    return data.vec();
}

/* Return whether NAME can be a file of the cache: a key, or one that was not
   finished.  Others in the folder are left alone.  */
bool isours(const std::string &name)
{
    size_t digits = name.find_first_not_of("0123456789abcdef");

    return digits == std::string::npos ? name.size() == 32
                                       : digits == 32 && name[32] == '.';
}

/* Return the files of the cache in the folder HOME.  Other processes may remove
   some of them meanwhile.  */
std::vector<Entry> listfiles(const fs::path &home)
{
    std::vector<Entry> all;
    std::error_code bad;

    for (fs::directory_iterator i(home, bad), end; !bad && i != end;
         i.increment(bad)) {
        std::error_code gone;

        if (!isours(i->path().filename().u8string()) ||
            i->symlink_status(gone).type() != fs::file_type::regular)
            continue;

        uintmax_t size = i->file_size(gone);
        if (gone)
            continue;

        fs::file_time_type used = i->last_write_time(gone);
        if (!gone)
            all.push_back({i->path(), size, used});
    }

    return all;
}

/* Remove the oldest files of the folder HOME if there are too many bytes.  */
void clean(const fs::path &home)
{
    std::vector<Entry> all = listfiles(home);
    uintmax_t total = 0;

    for (const Entry &entry : all)
        total += entry.size;
    if (total <= mostbytes)
        return;

    std::sort(all.begin(), all.end(),
              [](const Entry &a, const Entry &b) { return a.used < b.used; });

    /* Remove a quarter more, so that this does not happen each time.  */
    for (const Entry &entry : all) {
        std::error_code bad;

        if (total <= mostbytes / 4 * 3)
            break;

        fs::remove(entry.path, bad);
        if (!bad)
            total -= entry.size;
    }
}

/* Write HEAD and DATA to the new file FD, and close it.  Return whether all of
   it was written.  */
bool store(int fd, const Header &head, llvm::ArrayRef<char> data)
{
    llvm::raw_fd_ostream file(fd, true);

    file.write(reinterpret_cast<const char *>(&head), sizeof head);
    file.write(data.data(), data.size());
    file.close();

    /* LLVM ends the process if nobody looks at an error.  */
    bool good = !file.has_error();
    file.clear_error();

    return good;
}

} // namespace

std::optional<std::vector<char>> loadcache(const std::string &key)
{
    fs::path home = folder();
    std::error_code bad;

    if (home.empty())
        return std::nullopt;

    fs::path path = home / key;
    auto data = contents(path);

    /* The time tells which files are still in use.  */
    if (data)
        fs::last_write_time(path, fs::file_time_type::clock::now(), bad);
    else
        fs::remove(path, bad);

    if (yo_flag("YOPI_LOG"))
        fprintf(stderr, "yopi: %s %s\n", data ? "found" : "missed",
                key.c_str());

    return data;
}

void savecache(const std::string &key, llvm::ArrayRef<char> data)
{
    using namespace llvm::sys::fs;

    fs::path home = folder();
    llvm::SmallString<128> name;
    std::error_code bad;
    int fd;

    if (home.empty())
        return;

    fs::path path = home / key;
    if (createUniqueFile(path.u8string() + ".%%%%%%%%%%%%", fd, name, OF_None,
                         owner_read | owner_write))
        return;

    Header head = {{}, data.size(), checksum(data)};
    memcpy(head.magic, magic, sizeof magic);

    fs::path unfinished = fs::u8path(name.begin(), name.end());
    bool good = store(fd, head, data);
    if (good)
        fs::rename(unfinished, path, bad);

    if (!good || bad)
        fs::remove(unfinished, bad);
    else
        clean(home);
}

} // namespace yo
