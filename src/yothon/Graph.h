//===- Graph.h - Operations on arrays and values ----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// An operation follows the rules of NumPy for shapes. It works on arrays, where
// it only adds a node to a graph that runs when somebody needs the elements,
// and on the values of a kernel, where it becomes a part of the kernel.
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_GRAPH_H
#define YOTHON_GRAPH_H

#include "Object.h"
#include "yo/Yo.h"
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <vector>

namespace yothon {

using yo::BinaryOp;
using yo::ElementType;
using yo::Tensor;
using yo::UnaryOp;

/// The exception yothon.Error.
extern PyObject *Error;

/// Throw the last error of Yo.
[[noreturn]] void failWithLastError();

/// The lengths of up to MaxRank dimensions.
struct Shape {
  int64_t Sizes[yo::MaxRank] = {};
  unsigned Rank = 0;

  Shape() = default;
  Shape(yo::ListRef<int64_t> List) {
    for (int64_t N : List)
      push(N);
  }

  void push(int64_t N) {
    if (Rank == yo::MaxRank)
      fail(PyExc_ValueError, "an array has at most %u dimensions", yo::MaxRank);
    Sizes[Rank++] = N;
  }
  int64_t &operator[](size_t I) { return Sizes[I]; }
  int64_t operator[](size_t I) const { return Sizes[I]; }
  const int64_t *begin() const { return Sizes; }
  const int64_t *end() const { return Sizes + Rank; }
  bool operator==(const Shape &S) const {
    return std::equal(begin(), end(), S.begin(), S.end());
  }
  operator yo::ListRef<int64_t>() const { return {Sizes, Rank}; }

  int64_t getNumElements() const {
    int64_t Count = 1;
    for (int64_t N : *this)
      Count *= N;
    return Count;
  }
};

/// What is known about a value without its elements.
struct Info {
  ElementType Ty;
  Shape Dims;
};

/// Numbers that tell two programs apart.
using Key = std::vector<int64_t>;
struct KeyHash {
  size_t operator()(const Key &K) const {
    uint64_t Hash = K.size();
    for (int64_t N : K)
      Hash = (Hash ^ uint64_t(N)) * 0x9e3779b97f4a7c15 ^ Hash >> 29;
    return Hash;
  }
};

/// An open device, with the kernels that computed graphs so far.
struct Device {
  std::unique_ptr<yo::Context> Ctx;
  std::string Name;
  std::unordered_map<Key, yo::Kernel, KeyHash> Kernels;
};

/// Memory of a device. A view of other memory keeps it alive.
struct Storage {
  Ref Dev;
  yo::Buffer Data;
  std::shared_ptr<Storage> Whole;

  /// What the memory belongs to, if it is not of Yo.
  std::shared_ptr<void> Owner = nullptr;

  ~Storage() { Data.release(); }

  Device &getDevice() const { return Box<Device>::get(Dev); }
};

enum class OpKind : uint8_t {
  Leaf,      ///< The elements are in memory.
  Number,    ///< One number, whose bits are the parameter. See NumberKind.
  Count,     ///< The numbers from 0 to the parameter.
  Unary,     ///< The code is a UnaryOp, and so on.
  Binary,    ///
  Select,    ///
  Fma,       ///
  Cast,      ///< To the type of the raw parameter.
  BitCast,   ///
  Reduce,    ///< Parameters: a bit for each axis, and whether to keep them.
  Product,   ///< The matrix product.
  Index,     ///< Parameters: four for each IndexItem.
  Permute,   ///< Parameters: the old axis for each new one.
  Broadcast, ///< Parameters: the new shape.
  Reshape    ///< Parameters: the new shape.
};

struct Op {
  OpKind Kind = OpKind::Leaf;
  int Code = 0;
  std::vector<int64_t> Params = {};
};

/// The code of a Number. A position is likely to change from one run of a loop
/// to the next, so it is never a constant of the compiled code.
enum NumberKind : int { IntegerNumber, FloatNumber, PositionNumber };

/// A part of a key such as a[2, 1:5, None, i].
enum IndexItem : int64_t {
  AtPosition, ///< One position, which counts from the end if it is negative.
  AtSlice,    ///< The start, the step and the length.
  AtNew,      ///< A new axis of length 1.
  AtArray,    ///< The positions are the input with this number.
  AtSliceFrom ///< As a slice, but the start is the input with this number.
};

struct Node;
using NodeRef = std::shared_ptr<Node>;

/// An array that is in memory, or that can be computed from others.
struct Node {
  Info Facts;
  Op What;
  std::vector<NodeRef> In;
  std::shared_ptr<Storage> Memory;

  /// The device, which is null if only numbers are used.
  Ref Dev;

  /// The most operations in a row that have to run.
  unsigned Depth = 0;

  /// The number of this node in the program that is built at the moment.
  unsigned Place = 0;
  uint64_t Visit = 0;
};

/// The places in a kernel that an argument or a variable stands for.
inline constexpr int NoMemory = -1, VariableMemory = -2;

/// An operand: an array, a value of a kernel, or the Size of an axis of it that
/// only the launch knows.
struct Value {
  NodeRef Array;
  Tensor Traced;
  int64_t Size = 0;

  /// The number of the argument if this is one, or VariableMemory.
  int Memory = NoMemory;

  Value() = default;
  Value(NodeRef N) : Array(std::move(N)) {}
  explicit Value(Tensor T, int Memory = NoMemory) : Traced(T), Memory(Memory) {}

  Info getInfo() const {
    if (Array)
      return Array->Facts;
    if (Size)
      return {yo::Index, {}};
    return {Traced.getType(), Traced.getShape()};
  }
};

//===----------------------------------------------------------------------===//
// Kernels
//===----------------------------------------------------------------------===//

/// Return what \p What gives for inputs with \p In, or throw.
Info infer(const Op &What, const std::vector<Info> &In);

/// Add \p What with the inputs \p In to \p K. The result has \p Out.
Tensor emit(yo::Kernel K, const Op &What, const std::vector<Tensor> &In,
            const Info &Out);

/// Store \p V to the part \p Part of \p Place, or combine them with \p Update.
/// The other inputs of the part are \p In, and only elements where \p Mask is
/// true change if there is one.
void emitStore(yo::Kernel K, Tensor Place, const Op &Part,
               const std::vector<Tensor> &In, const Info &Out, Tensor V,
               const BinaryOp *Update = nullptr, Tensor Mask = {});

//===----------------------------------------------------------------------===//
// Arrays
//===----------------------------------------------------------------------===//

/// Return new memory for an array.
NodeRef allocate(PyObject *Dev, const Info &Facts);

/// Return the array with the elements \p Bytes.
NodeRef upload(PyObject *Dev, const Info &Facts, const void *Bytes);

/// Return the elements of \p N, which is in memory, in the shape \p Dims.
NodeRef view(const NodeRef &N, const Shape &Dims);

/// Return some elements of the first axis without a copy.
NodeRef slice(const NodeRef &N, int64_t First, int64_t Count);

/// Return memory that is not of Yo as an array, which keeps \p Owner.
NodeRef wrapMemory(PyObject *Dev, const Info &Facts, void *Memory,
                   std::shared_ptr<void> Owner);

/// Compute \p N, so that it is in memory.
void evaluate(Node &N);

/// Store \p V to the part \p Part of the array \p Dest, with the inputs \p In.
void assign(NodeRef &Dest, const Op &Part, const std::vector<NodeRef> &In,
            const NodeRef &V);

/// Make sure that no other array sees what is written to \p N.
void makeUnique(NodeRef &N);

/// Return the device for operations on \p In, which may be null.
Ref getDevice(const std::vector<Value> &In);

/// Return the number \p What, as an array of any device or in the open kernel.
Value createNumber(Op What, ElementType Ty);

/// Return the result of \p What for \p In, as an array or in the open kernel.
Value apply(Op What, std::vector<Value> In);

} // namespace yothon

#endif // YOTHON_GRAPH_H
