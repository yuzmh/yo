//===- Cache.cpp - The cache on disk --------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A file is written under another name first and then renamed, so that several
// processes can use the cache at once and never see half of a file.
//
//===----------------------------------------------------------------------===//

#include "yo/Support/Cache.h"
#include "yo/Support/Error.h"
#include "yo/Support/Host.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/CachePruning.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace yo {

namespace {

/// The oldest files go when all together are larger than this.
constexpr uint64_t MaxBytes = uint64_t(512) << 20;

/// LLVM only removes files that begin like this.
constexpr char Prefix[] = "llvmcache-";

constexpr char Magic[8] = {'Y', 'O', 0, 0, 0, 0, 0, 3};

/// What a file starts with.
struct FileHeader {
  char Magic[8];
  uint64_t Size;
  uint64_t Sum;
};

uint64_t checksum(llvm::ArrayRef<char> Data) {
  return llvm::xxh3_64bits(llvm::StringRef(Data.data(), Data.size()));
}

/// Return the folder of the cache, and create it if it is missing. The path is
/// empty if there is none.
fs::path folder() {
#ifdef _WIN32
  const char *Home = getenv("USERPROFILE");
#else
  const char *Home = getenv("HOME");
#endif
  const char *Off = getenv("YO_CACHE");
  const char *Own = getenv("YO_HOME");
  fs::path Path;

  if (Off && !strcmp(Off, "0"))
    return {};

  if (Own && *Own)
    Path = Own;
  else if (Home && fs::path(Home).is_absolute())
    Path = fs::path(Home) / ".yo";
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
std::optional<std::vector<char>> contents(const fs::path &Path) {
  auto File = llvm::MemoryBuffer::getFile(Path.u8string(), false, false);
  FileHeader Head;

  if (!File || (*File)->getBufferSize() < sizeof Head)
    return std::nullopt;

  llvm::ArrayRef<char> All((*File)->getBufferStart(), (*File)->getBufferSize());
  llvm::ArrayRef<char> Data = All.drop_front(sizeof Head);
  memcpy(&Head, All.data(), sizeof Head);

  if (memcmp(Head.Magic, Magic, sizeof Magic) || Head.Size != Data.size() ||
      Head.Sum != checksum(Data))
    return std::nullopt;

  return Data.vec();
}

/// Remove the files of the folder \p Home that were not used for the longest
/// time if there are too many bytes. LLVM looks at most every 20 minutes.
void clean(const fs::path &Home) {
  llvm::CachePruningPolicy Policy;
  Policy.Expiration = std::chrono::seconds(0);
  Policy.MaxSizePercentageOfAvailableSpace = 0;
  Policy.MaxSizeBytes = MaxBytes;
  if (auto Done = llvm::pruneCache(Home.u8string(), Policy); !Done)
    llvm::consumeError(Done.takeError());
}

/// Note that the file \p Path is still in use.
void touch(const fs::path &Path) {
  int Fd;
  if (llvm::sys::fs::openFileForReadWrite(Path.u8string(), Fd,
                                          llvm::sys::fs::CD_OpenExisting,
                                          llvm::sys::fs::OF_None))
    return;
  (void)llvm::sys::fs::setLastAccessAndModificationTime(
      Fd, std::chrono::system_clock::now());
  (void)llvm::sys::Process::SafelyCloseFileDescriptor(Fd);
}

/// Write \p Head and \p Data to the new file \p Fd, and close it. Return
/// whether all of it was written.
bool store(int Fd, const FileHeader &Head, llvm::ArrayRef<char> Data) {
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

std::optional<std::vector<char>> loadFromCache(const std::string &Key) {
  fs::path Home = folder();
  std::error_code Bad;

  if (Home.empty())
    return std::nullopt;

  fs::path Path = Home / (Prefix + Key);
  auto Data = contents(Path);

  // The time tells which files are still in use.
  if (Data)
    touch(Path);
  else
    fs::remove(Path, Bad);

  if (isFlagSet("YO_LOG"))
    fprintf(stderr, "yo: %s %s\n", Data ? "found" : "missed", Key.c_str());

  return Data;
}

void saveToCache(const std::string &Key, llvm::ArrayRef<char> Data) {
  using namespace llvm::sys::fs;

  fs::path Home = folder();
  llvm::SmallString<128> Name;
  std::error_code Bad;
  int Fd;

  if (Home.empty())
    return;

  fs::path Path = Home / (Prefix + Key);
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

} // namespace yo
