//===- Cache.cpp - The cache on disk --------------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A file is written under another name first and then renamed, so that several
// processes can use the cache at once and never see half of a file.
//
//===----------------------------------------------------------------------===//

#include "yopi/Support/Cache.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include "yopi/Support/Error.h"
#include "yopi/Support/Host.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"

namespace fs = std::filesystem;

namespace yopi {

namespace {

/// The oldest files go when all together are larger than this.
constexpr uintmax_t MaxBytes = uintmax_t(512) << 20;

constexpr char Magic[8] = {'Y', 'O', 'P', 'I', 0, 0, 0, 2};

/// What a file starts with.
struct FileHeader {
    char Magic[8];
    uint64_t Size;
    uint64_t Sum;
};

/// A file of the cache, for cleaning.
struct CacheEntry {
    fs::path Path;
    uintmax_t Size;
    fs::file_time_type Used;
};

uint64_t checksum(llvm::ArrayRef<char> Data)
{
    return llvm::xxh3_64bits(llvm::StringRef(Data.data(), Data.size()));
}

/// Return the folder of the cache, and create it if it is missing. The path is
/// empty if there is none.
fs::path folder()
{
#ifdef _WIN32
    const char *home = getenv("USERPROFILE");
#else
    const char *Home = getenv("HOME");
#endif
    const char *Off = getenv("YOPI_CACHE");
    const char *Own = getenv("YOPI_HOME");
    fs::path Path;

    if (Off && !strcmp(Off, "0"))
        return {};

    if (Own && *Own)
        Path = Own;
    else if (Home && fs::path(Home).is_absolute())
        Path = fs::path(Home) / ".yopi";
    else
        return {};

    // The files are code that will run, so nobody else may write them.
    // std::filesystem cannot make a folder that is private from the start.
    if (llvm::sys::fs::create_directory(Path.u8string(), true,
                                        llvm::sys::fs::owner_all) ||
        !isPrivate(Path))
        return {};

    return Path;
}

/// Return what the file \p Path contains, unless it is damaged.
std::optional<std::vector<char>> contents(const fs::path &Path)
{
    auto File = llvm::MemoryBuffer::getFile(Path.u8string(), false, false);
    FileHeader Head;

    if (!File || (*File)->getBufferSize() < sizeof Head)
        return std::nullopt;

    llvm::ArrayRef<char> All((*File)->getBufferStart(),
                             (*File)->getBufferSize());
    llvm::ArrayRef<char> Data = All.drop_front(sizeof Head);
    memcpy(&Head, All.data(), sizeof Head);

    if (memcmp(Head.Magic, Magic, sizeof Magic) || Head.Size != Data.size() ||
        Head.Sum != checksum(Data))
        return std::nullopt;

    return Data.vec();
}

/// Return whether \p Name can be a file of the cache: a key, or one that was
/// not finished. Others in the folder are left alone.
bool isOwnFile(const std::string &Name)
{
    size_t Digits = Name.find_first_not_of("0123456789abcdef");

    return Digits == std::string::npos ? Name.size() == 32
                                       : Digits == 32 && Name[32] == '.';
}

/// Return the files of the cache in the folder \p Home. Other processes may
/// remove some of them meanwhile.
std::vector<CacheEntry> listFiles(const fs::path &Home)
{
    std::vector<CacheEntry> All;
    std::error_code Bad;

    for (fs::directory_iterator I(Home, Bad), End; !Bad && I != End;
         I.increment(Bad)) {
        std::error_code Gone;

        if (!isOwnFile(I->path().filename().u8string()) ||
            I->symlink_status(Gone).type() != fs::file_type::regular)
            continue;

        uintmax_t Size = I->file_size(Gone);
        if (Gone)
            continue;

        fs::file_time_type Used = I->last_write_time(Gone);
        if (!Gone)
            All.push_back({I->path(), Size, Used});
    }

    return All;
}

/// Remove the oldest files of the folder \p Home if there are too many bytes.
void clean(const fs::path &Home)
{
    std::vector<CacheEntry> All = listFiles(Home);
    uintmax_t Total = 0;

    for (const CacheEntry &Entry : All)
        Total += Entry.Size;
    if (Total <= MaxBytes)
        return;

    std::sort(All.begin(), All.end(),
              [](const CacheEntry &A, const CacheEntry &B) { return A.Used < B.Used; });

    // Remove a quarter more, so that this does not happen each time.
    for (const CacheEntry &Entry : All) {
        std::error_code Bad;

        if (Total <= MaxBytes / 4 * 3)
            break;

        fs::remove(Entry.Path, Bad);
        if (!Bad)
            Total -= Entry.Size;
    }
}

/// Write \p Head and \p Data to the new file \p Fd, and close it. Return
/// whether all of it was written.
bool store(int Fd, const FileHeader &Head, llvm::ArrayRef<char> Data)
{
    llvm::raw_fd_ostream File(Fd, true);

    File.write(reinterpret_cast<const char *>(&Head), sizeof Head);
    File.write(Data.data(), Data.size());
    File.close();

    // LLVM ends the process if nobody looks at an error.
    bool Good = !File.has_error();
    File.clear_error();

    return Good;
}

} // namespace

std::optional<std::vector<char>> loadFromCache(const std::string &Key)
{
    fs::path Home = folder();
    std::error_code Bad;

    if (Home.empty())
        return std::nullopt;

    fs::path Path = Home / Key;
    auto Data = contents(Path);

    // The time tells which files are still in use.
    if (Data)
        fs::last_write_time(Path, fs::file_time_type::clock::now(), Bad);
    else
        fs::remove(Path, Bad);

    if (isFlagSet("YOPI_LOG"))
        fprintf(stderr, "yopi: %s %s\n", Data ? "found" : "missed",
                Key.c_str());

    return Data;
}

void saveToCache(const std::string &Key, llvm::ArrayRef<char> Data)
{
    using namespace llvm::sys::fs;

    fs::path Home = folder();
    llvm::SmallString<128> Name;
    std::error_code Bad;
    int Fd;

    if (Home.empty())
        return;

    fs::path Path = Home / Key;
    if (createUniqueFile(Path.u8string() + ".%%%%%%%%%%%%", Fd, Name, OF_None,
                         owner_read | owner_write))
        return;

    FileHeader Head = {{}, Data.size(), checksum(Data)};
    memcpy(Head.Magic, Magic, sizeof Magic);

    fs::path Unfinished = fs::u8path(Name.begin(), Name.end());
    bool Good = store(Fd, Head, Data);
    if (Good)
        fs::rename(Unfinished, Path, Bad);

    if (!Good || Bad)
        fs::remove(Unfinished, Bad);
    else
        clean(Home);
}

} // namespace yopi
