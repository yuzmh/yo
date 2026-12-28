//===- Context.cpp - Devices and buffers ----------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Context.h"
#include "yo/Impl.h"
#include "yo/Pipeline.h"
#include "yo/Support/Error.h"

using namespace mlir;
using namespace yo;
using namespace yo::detail;

ContextImpl::ContextImpl(std::unique_ptr<Device> Dev, bool UseDiskCache)
    : MLIRCtx(getDialects(), MLIRContext::Threading::DISABLED),
      Dev(std::move(Dev)), UseDiskCache(UseDiskCache) {
  MLIRCtx.loadDialect<YoDialect>();
  Module = ModuleOp::create(UnknownLoc::get(&MLIRCtx));
}

ContextImpl::~ContextImpl() {
  (void)Dev->wait();

  for (auto &B : Buffers) {
    if (B->IsOwner)
      Dev->release(B->Memory, B->Size);
  }
  for (auto &P : Programs) {
    if (P->Data)
      Dev->release(P->Data, P->Constants.size());
  }
  if (Arena)
    Dev->release(Arena, ArenaSize);
}

static std::unique_ptr<Device> openDevice(StringRef Name,
                                          const ContextOptions &Options) {
  if (Name == "cpu")
    return openCPU(Options.NumThreads);
  if (Name == "rocm")
    return openROCm(0);

  StringRef Number = Name;
  unsigned Idx;
  if (Number.consume_front("rocm:") && !Number.getAsInteger(10, Idx) &&
      Idx < 1024)
    return openROCm(int(Idx));

  (void)reportError("there is no device \"%s\"; use \"cpu\" or \"rocm:0\"",
                    Name.str().c_str());
  return nullptr;
}

unsigned yo::getNumDevices(const char *Kind) {
  StringRef Name(Kind ? Kind : "");
  if (Name == "cpu")
    return 1;
  return Name == "rocm" ? countROCm() : 0;
}

std::unique_ptr<Context> Context::create(const char *Name,
                                         const ContextOptions &Options) {
  if (!Name) {
    (void)reportError("a context needs the name of a device");
    return nullptr;
  }

  auto Dev = openDevice(Name, Options);
  if (!Dev)
    return nullptr;

  return std::unique_ptr<Context>(new Context(
      std::make_unique<ContextImpl>(std::move(Dev), Options.UseDiskCache)));
}

Context::Context(std::unique_ptr<ContextImpl> Impl) : Impl(std::move(Impl)) {}
Context::~Context() = default;

Function Context::createFunction() {
  return Function(&Impl->Functions.emplace_back(*Impl, /*IsKernel=*/false));
}

Kernel Context::createKernel() {
  return Kernel(&Impl->Functions.emplace_back(*Impl, /*IsKernel=*/true));
}

bool Context::wait() { return succeeded(Impl->Dev->wait()); }

bool Context::isIdle() const { return Impl->Dev->isIdle(); }

void Context::trim() {
  // The next launch gets a new arena.
  if (Impl->Arena && succeeded(Impl->Dev->wait())) {
    Impl->Dev->release(Impl->Arena, Impl->ArenaSize);
    Impl->Arena = nullptr;
    Impl->ArenaSize = 0;
    ++Impl->Epoch;
  }
  Impl->Dev->trim();
}

DeviceInfo Context::getDeviceInfo() const { return Impl->Dev->getInfo(); }

bool Context::supportsType(ElementType Ty) const {
  Type T = convertType(&Impl->MLIRCtx, Ty);
  return T && isSupported(Impl->Dev->Target, T);
}

void *Context::getNativeQueue() const { return Impl->Dev->getNativeQueue(); }

//===----------------------------------------------------------------------===//
// Buffers
//===----------------------------------------------------------------------===//

/// Memory of the device has this alignment, which kernels rely on.
static constexpr size_t Alignment = 64;

/// Return the bytes of a buffer, or 0 after an error.
static size_t getBufferBytes(ElementType Ty, ListRef<int64_t> Shape) {
  if (Shape.size() > MaxRank) {
    (void)reportError("a buffer has 0 to %u dimensions", MaxRank);
    return 0;
  }
  if (!getStorageBits(Ty)) {
    (void)reportError("a buffer needs a valid type");
    return 0;
  }
  for (size_t I = 0; I < Shape.size(); ++I) {
    if (Shape[I] < 1) {
      (void)reportError("dimension %zu of a buffer is less than 1", I);
      return 0;
    }
  }
  size_t Size = getNumBytes(Ty, {Shape.data(), Shape.size()});
  if (!Size)
    (void)reportError("the buffer is too large");
  return Size;
}

/// Add a buffer to \p Ctx.
static Buffer addBuffer(ContextImpl &Ctx, ElementType Ty,
                        ArrayRef<int64_t> Shape, size_t Size, void *Memory,
                        bool IsOwner) {
  Ctx.Buffers.push_back(std::unique_ptr<BufferImpl>(new BufferImpl{
      Ctx, Ty, SmallVector<int64_t, 4>(Shape), Size, Memory, IsOwner}));
  return Buffer(Ctx.Buffers.back().get());
}

Buffer Context::createBuffer(ElementType Ty, ListRef<int64_t> Shape) {
  size_t Size = getBufferBytes(Ty, Shape);
  if (!Size)
    return {};

  void *Memory = Impl->Dev->allocate(Size);
  if (!Memory) {
    (void)reportError("there is no memory for a buffer of %zu bytes", Size);
    return {};
  }
  return addBuffer(*Impl, Ty, {Shape.data(), Shape.size()}, Size, Memory,
                   /*IsOwner=*/true);
}

Buffer Context::wrapMemory(ElementType Ty, ListRef<int64_t> Shape,
                           void *Memory) {
  size_t Size = getBufferBytes(Ty, Shape);
  if (!Size)
    return {};
  if (!Memory || reinterpret_cast<uintptr_t>(Memory) % Alignment) {
    (void)reportError("the memory of a buffer has to be aligned to %zu bytes",
                      Alignment);
    return {};
  }
  return addBuffer(*Impl, Ty, {Shape.data(), Shape.size()}, Size, Memory,
                   /*IsOwner=*/false);
}

Buffer Buffer::slice(int64_t First, int64_t Count) const {
  if (!Impl || Impl->Shape.empty()) {
    (void)reportError("a slice needs a buffer with a dimension");
    return {};
  }
  int64_t Length = Impl->Shape[0];
  if (First < 0 || Count < 1 || First > Length || Count > Length - First) {
    (void)reportError("the slice reaches out of the %lld elements",
                      (long long)Length);
    return {};
  }

  // Neither product overflows, as the whole buffer has more bits.
  uint64_t Bits = getStorageBits(Impl->Ty);
  for (int64_t Dim : ArrayRef(Impl->Shape).drop_front())
    Bits *= uint64_t(Dim);
  uint64_t Offset = Bits * uint64_t(First);
  if (Offset % (8 * Alignment)) {
    (void)reportError("a slice has to begin at a multiple of %zu bytes",
                      Alignment);
    return {};
  }

  SmallVector<int64_t, 4> Shape(Impl->Shape);
  Shape[0] = Count;
  return addBuffer(Impl->Ctx, Impl->Ty, Shape, getNumBytes(Impl->Ty, Shape),
                   static_cast<char *>(Impl->Memory) + Offset / 8,
                   /*IsOwner=*/false);
}

void Buffer::release() {
  if (!Impl)
    return;

  ContextImpl &Ctx = Impl->Ctx;
  if (Impl->IsOwner)
    Ctx.Dev->release(Impl->Memory, Impl->Size);
  ++Ctx.Epoch;

  auto It =
      llvm::find_if(Ctx.Buffers, [&](auto &B) { return B.get() == Impl; });
  std::swap(*It, Ctx.Buffers.back());
  Ctx.Buffers.pop_back();
  Impl = nullptr;
}

/// Check that \p B has \p Size bytes from the byte \p Offset on.
static LogicalResult checkPart(const BufferImpl *B, size_t Offset,
                               size_t Size) {
  if (!B)
    return reportError("the buffer is null");
  if (Offset > B->Size || Size > B->Size - Offset)
    return reportError("%zu bytes from byte %zu are more than the %zu bytes "
                       "of the buffer",
                       Size, Offset, B->Size);
  return success();
}

bool Buffer::write(const void *Source) {
  return write(Source, 0, getSizeInBytes());
}

bool Buffer::write(const void *Source, size_t Offset, size_t Size) {
  if (failed(checkPart(Impl, Offset, Size)))
    return false;
  if (!Source)
    return succeeded(reportError("a write needs memory to read from"));
  return succeeded(Impl->Ctx.Dev->write(
      static_cast<char *>(Impl->Memory) + Offset, Source, Size));
}

bool Buffer::read(void *Target) const {
  return read(Target, 0, getSizeInBytes());
}

bool Buffer::read(void *Target, size_t Offset, size_t Size) const {
  if (failed(checkPart(Impl, Offset, Size)))
    return false;
  if (!Target)
    return succeeded(reportError("a read needs memory to write to"));
  return succeeded(Impl->Ctx.Dev->read(
      Target, static_cast<char *>(Impl->Memory) + Offset, Size));
}

bool Buffer::copyFrom(Buffer Source) {
  if (Source.getSizeInBytes() != getSizeInBytes())
    return succeeded(reportError("a copy needs buffers of the same size"));
  return copyFrom(Source, 0, 0, getSizeInBytes());
}

bool Buffer::copyFrom(Buffer Source, size_t SourceOffset, size_t Offset,
                      size_t Size) {
  if (failed(checkPart(Source.Impl, SourceOffset, Size)) ||
      failed(checkPart(Impl, Offset, Size)))
    return false;
  if (&Source.Impl->Ctx != &Impl->Ctx)
    return succeeded(reportError("a copy needs buffers of one context"));

  char *To = static_cast<char *>(Impl->Memory) + Offset;
  char *From = static_cast<char *>(Source.Impl->Memory) + SourceOffset;
  if (To < From + Size && From < To + Size)
    return !Size || succeeded(reportError("the parts of a copy overlap"));
  return succeeded(Impl->Ctx.Dev->copy(To, From, Size));
}

bool Buffer::fill(uint8_t Byte) {
  if (failed(checkPart(Impl, 0, 0)))
    return false;
  return succeeded(Impl->Ctx.Dev->fill(Impl->Memory, Byte, Impl->Size));
}

ElementType Buffer::getElementType() const {
  return Impl ? Impl->Ty : ElementType();
}

int Buffer::getRank() const { return Impl ? int(Impl->Shape.size()) : -1; }

int64_t Buffer::getDimSize(int I) const {
  return I >= 0 && I < getRank() ? Impl->Shape[size_t(I)] : -1;
}

ListRef<int64_t> Buffer::getShape() const {
  if (!Impl)
    return {};
  return {Impl->Shape.data(), Impl->Shape.size()};
}

int64_t Buffer::getNumElements() const {
  return Impl ? yo::getNumElements(Impl->Shape) : 0;
}

size_t Buffer::getSizeInBytes() const { return Impl ? Impl->Size : 0; }

void *Buffer::getData() const {
  return Impl && !Impl->Ctx.Dev->Target.IsGPU ? Impl->Memory : nullptr;
}

void *Buffer::getDevicePointer() const { return Impl ? Impl->Memory : nullptr; }
