//===- CompiledKernel.cpp - Kernels as bytes ------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Runtime/CompiledKernel.h"
#include <cstring>
#include <type_traits>

namespace yopi {

namespace {

/// Appends numbers and lists to bytes.
struct BlobWriter {
    std::vector<char> Bytes;

    void getRaw(const void *From, size_t Size)
    {
        auto *P = static_cast<const char *>(From);
        Bytes.insert(Bytes.end(), P, P + Size);
    }

    void number(uint64_t V) { getRaw(&V, sizeof V); }

    template <typename T> void list(const T *From, size_t Count)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        number(Count);
        getRaw(From, Count * sizeof(T));
    }
};

/// Takes them again. After the first problem, all results are empty.
struct BlobReader {
    llvm::ArrayRef<char> Bytes;
    bool Good = true;

    void getRaw(void *To, size_t Size)
    {
        if (!Good || Size > Bytes.size()) {
            Good = false;
            return;
        }
        if (Size)
            memcpy(To, Bytes.data(), Size);
        Bytes = Bytes.drop_front(Size);
    }

    uint64_t number()
    {
        uint64_t V = 0;
        getRaw(&V, sizeof V);
        return Good ? V : 0;
    }

    template <typename List> void list(List &To)
    {
        using T = typename List::value_type;
        uint64_t Count = number();

        if (Count > Bytes.size() / sizeof(T)) {
            Good = false;
            return;
        }
        To.resize(Count);
        getRaw(To.data(), Count * sizeof(T));
    }
};

/// Return whether all numbers of \p P point to something that exists.
bool isValid(const CompiledKernel &P, size_t Depth = 0)
{
    size_t Slots = P.Slots.size();

    for (const Command &C : P.Commands) {
        bool UsesPair = C.Kind == CommandKind::Copy || C.Kind == CommandKind::Swap;

        if (C.Kind > CommandKind::Swap || (UsesPair && (C.A >= Slots || C.B >= Slots)))
            return false;
        if (C.Kind == CommandKind::Step && C.A >= P.Names.size())
            return false;
        if (C.Kind == CommandKind::Loop)
            Depth++;
        if (C.Kind == CommandKind::End && !Depth--)
            return false;

        for (uint32_t S : C.Slots) {
            if (S >= Slots)
                return false;
        }
        for (uint32_t L : C.Loops) {
            if (L >= Depth)
                return false;
        }
    }

    return Depth == 0;
}

} // namespace

std::vector<char> pack(const CompiledKernel &P)
{
    BlobWriter W;

    W.number(P.ArenaSize);
    W.list(P.Slots.data(), P.Slots.size());

    W.number(P.Commands.size());
    for (const Command &C : P.Commands) {
        W.number(uint64_t(C.Kind));
        W.number(C.A);
        W.number(C.B);
        W.number(C.Size);
        W.getRaw(&C.Extent, sizeof C.Extent);
        W.list(C.Slots.data(), C.Slots.size());
        W.list(C.Loops.data(), C.Loops.size());
    }

    W.number(P.Names.size());
    for (const std::string &Name : P.Names)
        W.list(Name.data(), Name.size());

    W.list(P.Constants.data(), P.Constants.size());
    W.list(P.Object.data(), P.Object.size());

    return std::move(W.Bytes);
}

std::unique_ptr<CompiledKernel> unpack(llvm::ArrayRef<char> Bytes)
{
    auto P = std::make_unique<CompiledKernel>();
    BlobReader R{Bytes};

    P->ArenaSize = R.number();
    R.list(P->Slots);

    for (uint64_t Left = R.number(); Left && R.Good; Left--) {
        Command C;
        C.Kind = CommandKind(R.number());
        C.A = uint32_t(R.number());
        C.B = uint32_t(R.number());
        C.Size = R.number();
        R.getRaw(&C.Extent, sizeof C.Extent);
        R.list(C.Slots);
        R.list(C.Loops);
        P->Commands.push_back(std::move(C));
    }

    for (uint64_t Left = R.number(); Left && R.Good; Left--)
        R.list(P->Names.emplace_back());

    R.list(P->Constants);
    R.list(P->Object);

    return R.Good && R.Bytes.empty() && isValid(*P) ? std::move(P) : nullptr;
}

} // namespace yopi
