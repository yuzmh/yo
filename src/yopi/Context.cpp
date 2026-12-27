//===- Context.cpp - Devices and buffers ----------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Context.h"
#include "yopi/Impl.h"
#include "yopi/Pipeline.h"
#include "yopi/Support/Error.h"

using namespace mlir;
using namespace yopi;
using namespace yopi::detail;

ContextImpl::ContextImpl(std::unique_ptr<Device> Dev)
    : MLIRCtx(getDialects(), MLIRContext::Threading::DISABLED),
      Dev(std::move(Dev)) {
  MLIRCtx.loadDialect<YopiDialect>();
  Module = ModuleOp::create(UnknownLoc::get(&MLIRCtx));
}

ContextImpl::~ContextImpl() {
  (void)Dev->wait();

  for (auto &B : Buffers)
    Dev->release(B->Memory, B->Size);
  for (auto &P : Programs) {
    if (P->Data)
      Dev->release(P->Data, P->Constants.size());
  }
  if (Arena)
    Dev->release(Arena, ArenaSize);
}

static std::unique_ptr<Device> openDevice(StringRef Name) {
  if (Name == "cpu")
    return openCPU();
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

std::unique_ptr<Context> Context::create(const char *Name) {
  if (!Name) {
    (void)reportError("a context needs the name of a device");
    return nullptr;
  }

  auto Dev = openDevice(Name);
  if (!Dev)
    return nullptr;

  return std::unique_ptr<Context>(
      new Context(std::make_unique<ContextImpl>(std::move(Dev))));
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

//===----------------------------------------------------------------------===//
// Buffers
//===----------------------------------------------------------------------===//

/// Check the numbers of a new buffer.
static LogicalResult checkShape(ElementType Ty, ListRef<int64_t> Shape) {
  if (Shape.size() > MaxRank)
    return reportError("a buffer has 0 to %u dimensions", MaxRank);
  if (!getStorageBits(Ty))
    return reportError("a buffer needs a valid type");
  for (size_t I = 0; I < Shape.size(); ++I) {
    if (Shape[I] < 1)
      return reportError("dimension %zu of a buffer is less than 1", I);
  }
  return success();
}

Buffer Context::createBuffer(ElementType Ty, ListRef<int64_t> Shape) {
  if (failed(checkShape(Ty, Shape)))
    return {};

  ArrayRef<int64_t> Dims(Shape.data(), Shape.size());
  size_t Size = getNumBytes(Ty, Dims);
  if (!Size) {
    (void)reportError("the buffer is too large");
    return {};
  }

  void *Memory = Impl->Dev->allocate(Size);
  if (!Memory) {
    (void)reportError("there is no memory for a buffer of %zu bytes", Size);
    return {};
  }

  Impl->Buffers.push_back(std::unique_ptr<BufferImpl>(new BufferImpl{
      *Impl, Ty, SmallVector<int64_t, 4>(Dims), Size, Memory}));
  return Buffer(Impl->Buffers.back().get());
}

void Buffer::release() {
  if (!Impl)
    return;

  ContextImpl &Ctx = Impl->Ctx;
  Ctx.Dev->release(Impl->Memory, Impl->Size);

  auto It = llvm::find_if(Ctx.Buffers,
                          [&](auto &B) { return B.get() == Impl; });
  std::swap(*It, Ctx.Buffers.back());
  Ctx.Buffers.pop_back();
  Impl = nullptr;
}

bool Buffer::write(const void *Source) {
  if (!Impl || !Source)
    return succeeded(reportError("a write needs a buffer and memory"));
  return succeeded(Impl->Ctx.Dev->write(Impl->Memory, Source, Impl->Size));
}

bool Buffer::read(void *Target) const {
  if (!Impl || !Target)
    return succeeded(reportError("a read needs a buffer and memory"));
  return succeeded(Impl->Ctx.Dev->read(Target, Impl->Memory, Impl->Size));
}

size_t Buffer::getSize() const { return Impl ? Impl->Size : 0; }

void *Buffer::getData() const {
  return Impl && !Impl->Ctx.Dev->Target.IsGPU ? Impl->Memory : nullptr;
}
