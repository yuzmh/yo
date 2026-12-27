//===- Linker.cpp - Objects for HIP ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// LLVM writes relocatable objects, while ROCm loads shared ones. The library
// amd_comgr links them. HIP needs it too, so it is wherever HIP is.
//
//===----------------------------------------------------------------------===//

#include "yo/Target/Linker.h"
#include "yo/Runtime/HIP.h"
#include "yo/Support/Error.h"
#include <cstdint>

using namespace llvm;

namespace yo {

namespace {

/// Objects of the library are numbers.
using ComgrHandle = uint64_t;

/// The version of the library that the following numbers belong to.
constexpr size_t WantMajor = 3;

/// The action that links relocatable objects to a shared one.
constexpr int LinkAction = 7;

/// Kinds of data.
enum ComgrKind : int { Log = 5, Relocatable = 7, Executable = 8 };

/// The functions of amd_comgr, or the reason why there are none.
struct Comgr {
  void (*GetVersion)(size_t *Major, size_t *Minor);
  int (*StatusText)(int Code, const char **Text);

  int (*NewData)(int Kind, ComgrHandle *Data);
  int (*FreeData)(ComgrHandle Data);
  int (*SetData)(ComgrHandle Data, size_t Size, const char *Bytes);
  int (*SetName)(ComgrHandle Data, const char *Name);
  int (*GetData)(ComgrHandle Data, size_t *Size, char *Bytes);

  int (*NewSet)(ComgrHandle *Set);
  int (*FreeSet)(ComgrHandle Set);
  int (*AddToSet)(ComgrHandle Set, ComgrHandle Data);
  int (*GetFromSet)(ComgrHandle Set, int Kind, size_t Idx, ComgrHandle *Data);

  int (*NewAction)(ComgrHandle *Action);
  int (*FreeAction)(ComgrHandle Action);
  int (*SetChip)(ComgrHandle Action, const char *Name);
  int (*SetLogging)(ComgrHandle Action, bool On);
  int (*Run)(int Kind, ComgrHandle Action, ComgrHandle Input,
             ComgrHandle Output);

  std::string Error;

  Comgr();

  void find(ROCmLibrary &L);
  LogicalResult check(int Code) const;
};

/// Look up all functions in \p L.
void Comgr::find(ROCmLibrary &L) {
  L.find(GetVersion, "amd_comgr_get_version");
  L.find(StatusText, "amd_comgr_status_string");

  L.find(NewData, "amd_comgr_create_data");
  L.find(FreeData, "amd_comgr_release_data");
  L.find(SetData, "amd_comgr_set_data");
  L.find(SetName, "amd_comgr_set_data_name");
  L.find(GetData, "amd_comgr_get_data");

  L.find(NewSet, "amd_comgr_create_data_set");
  L.find(FreeSet, "amd_comgr_destroy_data_set");
  L.find(AddToSet, "amd_comgr_data_set_add");
  L.find(GetFromSet, "amd_comgr_action_data_get_data");

  L.find(NewAction, "amd_comgr_create_action_info");
  L.find(FreeAction, "amd_comgr_destroy_action_info");
  L.find(SetChip, "amd_comgr_action_info_set_isa_name");
  L.find(SetLogging, "amd_comgr_action_info_set_logging");
  L.find(Run, "amd_comgr_do_action");
}

Comgr::Comgr() {
  ROCmLibrary Library({
#ifdef _WIN32
      "amd_comgr_3.dll", "amd_comgr.dll"
#else
      "libamd_comgr.so.3"
#endif
  });

  if (Library.Error.empty())
    find(Library);

  if (!Library.Error.empty()) {
    Error = "cannot open amd_comgr, the linker of ROCm: " + Library.Error;
    return;
  }

  size_t Major = 0, Minor = 0;
  GetVersion(&Major, &Minor);
  if (Major != WantMajor)
    Error = "amd_comgr has version " + std::to_string(Major) + "." +
            std::to_string(Minor) + ", but Yo needs version " +
            std::to_string(WantMajor);
}

/// Set the error and fail unless \p Code is 0.
LogicalResult Comgr::check(int Code) const {
  if (!Code)
    return success();

  const char *Text = nullptr;
  StatusText(Code, &Text);

  return reportError("amd_comgr cannot link a kernel: %s",
                     Text ? Text : "unknown error");
}

/// An object of the library that is freed at the end.
struct OwnedHandle {
  int (*Release)(ComgrHandle);
  ComgrHandle Raw = 0;

  explicit OwnedHandle(int (*Release)(ComgrHandle)) : Release(Release) {}
  OwnedHandle(const OwnedHandle &) = delete;
  OwnedHandle &operator=(const OwnedHandle &) = delete;

  ~OwnedHandle() {
    if (Raw)
      Release(Raw);
  }
};

/// Set \p Bytes to the first data of \p Kind in \p Set. This can fail.
LogicalResult getFirst(const Comgr &C, const OwnedHandle &Set, ComgrKind Kind,
                       std::vector<char> &Bytes) {
  OwnedHandle Data(C.FreeData);
  size_t Size = 0;

  if (failed(C.check(C.GetFromSet(Set.Raw, Kind, 0, &Data.Raw))) ||
      failed(C.check(C.GetData(Data.Raw, &Size, nullptr))))
    return failure();

  Bytes.resize(Size);

  return C.check(C.GetData(Data.Raw, &Size, Bytes.data()));
}

/// Set the error for a link that ended with \p Code, and return failure.
LogicalResult reportLinkError(const Comgr &C, const OwnedHandle &Output,
                              int Code) {
  std::vector<char> Log;

  if (failed(getFirst(C, Output, ComgrKind::Log, Log)) || Log.empty())
    return C.check(Code);

  return reportError("amd_comgr cannot link a kernel: %.*s", int(Log.size()),
                     Log.data());
}

} // namespace

LogicalResult linkObjects(ArrayRef<std::vector<char>> Objects,
                          const std::string &Chip, std::vector<char> &Image) {
  static const Comgr C;

  if (!C.Error.empty())
    return reportError("%s", C.Error.c_str());

  std::string Name = "amdgcn-amd-amdhsa--" + Chip;
  OwnedHandle Input(C.FreeSet), Output(C.FreeSet);
  OwnedHandle Action(C.FreeAction);

  if (failed(C.check(C.NewSet(&Input.Raw))) ||
      failed(C.check(C.NewSet(&Output.Raw))) ||
      failed(C.check(C.NewAction(&Action.Raw))))
    return failure();

  for (size_t I = 0; I < Objects.size(); ++I) {
    // The set keeps the data.
    OwnedHandle Data(C.FreeData);
    std::string File = "step" + std::to_string(I) + ".o";
    if (failed(C.check(C.NewData(Relocatable, &Data.Raw))) ||
        failed(C.check(
            C.SetData(Data.Raw, Objects[I].size(), Objects[I].data()))) ||
        failed(C.check(C.SetName(Data.Raw, File.c_str()))) ||
        failed(C.check(C.AddToSet(Input.Raw, Data.Raw))))
      return failure();
  }

  if (failed(C.check(C.SetChip(Action.Raw, Name.c_str()))) ||
      failed(C.check(C.SetLogging(Action.Raw, true))))
    return failure();

  if (int Code = C.Run(LinkAction, Action.Raw, Input.Raw, Output.Raw))
    return reportLinkError(C, Output, Code);

  return getFirst(C, Output, Executable, Image);
}

} // namespace yo
