//===- Emit.cpp - Operations as parts of a kernel -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Graph.h"
#include <bit>

using namespace yothon;

//===----------------------------------------------------------------------===//
// Types and shapes
//===----------------------------------------------------------------------===//

/// Return the shape that \p A and \p B both extend to.
static Shape broadcast(const Shape &A, const Shape &B) {
  const Shape &Long = A.Rank < B.Rank ? B : A, &Short = A.Rank < B.Rank ? A : B;
  Shape Out = Long;
  for (unsigned I = 0; I < Short.Rank; ++I) {
    int64_t &N = Out[Long.Rank - Short.Rank + I];
    if (N == 1)
      N = Short[I];
    else if (Short[I] != 1 && Short[I] != N)
      fail(PyExc_ValueError,
           "the shapes of the operands do not fit: axis %d "
           "has different lengths",
           int(I) - int(Short.Rank));
  }
  return Out;
}

static Shape inferProduct(const Shape &A, const Shape &B) {
  if (!A.Rank || !B.Rank)
    fail(PyExc_ValueError, "a matrix product needs arrays with axes");
  if (A[A.Rank - 1] != B[B.Rank > 1 ? B.Rank - 2 : 0])
    fail(PyExc_ValueError, "the inner axes of a matrix product have different "
                           "lengths");
  Shape X, Y;
  for (unsigned I = 0; I + 2 < A.Rank; ++I)
    X.push(A[I]);
  for (unsigned I = 0; I + 2 < B.Rank; ++I)
    Y.push(B[I]);
  Shape Out = broadcast(X, Y);
  if (A.Rank > 1)
    Out.push(A[A.Rank - 2]);
  if (B.Rank > 1)
    Out.push(B[B.Rank - 1]);
  return Out;
}

static Shape inferIndex(const Op &What, const std::vector<Info> &In) {
  Shape Out;
  for (size_t I = 0; I < What.Params.size(); I += 4) {
    const int64_t *Item = &What.Params[I];
    if (Item[0] == AtSlice || Item[0] == AtSliceFrom)
      Out.push(Item[3]);
    else if (Item[0] == AtNew)
      Out.push(1);
    else if (Item[0] == AtArray)
      for (int64_t N : In[size_t(Item[1])].Dims)
        Out.push(N);
  }
  return Out;
}

Info yothon::infer(const Op &What, const std::vector<Info> &In) {
  Info Out;
  if (!In.empty())
    Out = In[0];
  switch (What.Kind) {
  case OpKind::Leaf:
  case OpKind::Number:
    break;
  case OpKind::Count:
    Out.Ty = yo::Index;
    Out.Dims.push(What.Params[0]);
    break;
  case OpKind::Unary:
    if (UnaryOp(What.Code) >= UnaryOp::IsNaN)
      Out.Ty = yo::Bool;
    break;
  case OpKind::Binary:
    if (BinaryOp(What.Code) >= BinaryOp::Eq)
      Out.Ty = yo::Bool;
    Out.Dims = broadcast(In[0].Dims, In[1].Dims);
    break;
  case OpKind::Select:
    Out.Ty = In[1].Ty;
    [[fallthrough]];
  case OpKind::Fma:
    Out.Dims = broadcast(broadcast(In[0].Dims, In[1].Dims), In[2].Dims);
    break;
  case OpKind::Cast:
  case OpKind::BitCast:
    Out.Ty = ElementType::getFromRaw(uint32_t(What.Params[0]));
    break;
  case OpKind::Reduce:
    Out.Dims = Shape();
    for (unsigned I = 0; I < In[0].Dims.Rank; ++I) {
      if (!(What.Params[0] >> I & 1))
        Out.Dims.push(In[0].Dims[I]);
      else if (What.Params[1])
        Out.Dims.push(1);
    }
    break;
  case OpKind::Product:
    Out.Dims = inferProduct(In[0].Dims, In[1].Dims);
    break;
  case OpKind::Index:
    Out.Dims = inferIndex(What, In);
    break;
  case OpKind::Permute:
    for (size_t I = 0; I < What.Params.size(); ++I)
      Out.Dims[I] = In[0].Dims[size_t(What.Params[I])];
    break;
  case OpKind::Reshape:
    Out.Dims = Shape(What.Params);
    break;
  case OpKind::Broadcast:
    Out.Dims = Shape(What.Params);
    if (!(broadcast(In[0].Dims, Out.Dims) == Out.Dims))
      fail(PyExc_ValueError, "the array does not extend to this shape");
    break;
  }
  return Out;
}

//===----------------------------------------------------------------------===//
// Code
//===----------------------------------------------------------------------===//

/// Return \p T, or throw what went wrong when it was built.
static Tensor checked(yo::Kernel K, Tensor T) {
  if (!T) {
    // This fails with the first mistake.
    K.compile();
    failWithLastError();
  }
  return T;
}

static std::vector<Tensor> createAxes(yo::Kernel K, const Shape &Dims) {
  std::vector<Tensor> Axes;
  for (int64_t N : Dims)
    Axes.push_back(checked(K, K.createAxis(N)));
  return Axes;
}

/// Return the element of \p T for the indices \p Axes of the shape \p Out, to
/// which \p T extends.
static Tensor getElement(yo::Kernel K, Tensor T, const Shape &Out,
                         const std::vector<Tensor> &Axes) {
  size_t Rank = size_t(T.getRank());
  if (!Rank)
    return T;
  std::vector<Tensor> At;
  for (size_t I = 0; I < Rank; ++I) {
    size_t J = Out.Rank - Rank + I;
    bool Repeats = T.getDim(int(I)) == 1 && Out[J] != 1;
    At.push_back(Repeats ? K.getInt(yo::Index, 0) : Axes[J]);
  }
  return T.at(At);
}

/// Return the result of \p Fn for each element, with the shape \p Out.
template <typename FnTy>
static Tensor forEach(yo::Kernel K, const std::vector<Tensor> &In,
                      const Shape &Out, FnTy Fn) {
  // The compiler knows operations on whole tensors, but only of one shape.
  if (std::all_of(In.begin(), In.end(), [&](Tensor T) {
        return !T.getRank() || Shape(T.getShape()) == Out;
      }))
    return Fn(In);
  std::vector<Tensor> Axes = createAxes(K, Out), Elements;
  for (Tensor T : In)
    Elements.push_back(getElement(K, T, Out, Axes));
  return bind(Fn(Elements), Axes);
}

/// Return the tensor with the shape \p Out that \p T extends to.
static Tensor spread(yo::Kernel K, Tensor T, const Shape &Out) {
  if (Shape(T.getShape()) == Out)
    return T;
  std::vector<Tensor> Axes = createAxes(K, Out);
  return bind(getElement(K, T, Out, Axes), Axes);
}

static Tensor emitReduce(yo::Kernel K, const Op &What, Tensor T) {
  std::vector<Tensor> Axes = createAxes(K, T.getShape()), Reduced, Kept;
  for (size_t I = 0; I < Axes.size(); ++I) {
    bool IsReduced = What.Params[0] >> I & 1;
    if (IsReduced)
      Reduced.push_back(Axes[I]);
    if (!IsReduced || What.Params[1])
      Kept.push_back(IsReduced ? K.createAxis(1) : Axes[I]);
  }
  Tensor Out = reduce(BinaryOp(What.Code), T.at(Axes), Reduced);
  return Kept.empty() ? Out : bind(Out, Kept);
}

static Tensor emitProduct(yo::Kernel K, Tensor A, Tensor B, const Shape &Out) {
  std::vector<Tensor> Axes = createAxes(K, Out);
  Tensor Inner = K.createAxis(A.getDim(A.getRank() - 1));
  const bool HasRow = A.getRank() > 1, HasColumn = B.getRank() > 1;
  const size_t Batch = Out.Rank - HasRow - HasColumn;

  // Extend the outer axes, and add the last ones.
  auto Get = [&](Tensor T, Tensor Row, Tensor Column) {
    size_t Outer = T.getRank() > 2 ? size_t(T.getRank()) - 2 : 0;
    std::vector<Tensor> At;
    for (size_t I = 0; I < Outer; ++I) {
      size_t J = Batch - Outer + I;
      At.push_back(T.getDim(int(I)) == 1 && Out[J] != 1 ? K.getInt(yo::Index, 0)
                                                        : Axes[J]);
    }
    if (Row)
      At.push_back(Row);
    if (Column)
      At.push_back(Column);
    return T.at(At);
  };
  Tensor X = Get(A, HasRow ? Axes[Batch] : Tensor(), Inner);
  Tensor Y = Get(B, Inner, HasColumn ? Axes[Batch + HasRow] : Tensor());
  Tensor Sum = sum(X * Y, {Inner});
  return Axes.empty() ? Sum : bind(Sum, Axes);
}

/// Return the elements of \p T in the shape \p Out. Each one computes where it
/// comes from.
static Tensor emitReshape(yo::Kernel K, Tensor T, const Shape &Out) {
  std::vector<Tensor> Axes = createAxes(K, Out), At(size_t(T.getRank()));
  Tensor Place = K.getInt(yo::Index, 0);
  for (size_t I = 0; I < Axes.size(); ++I)
    Place = Place * Out[I] + Axes[I];
  for (size_t I = At.size(); I--;) {
    At[I] = I ? Place % T.getDim(int(I)) : Place;
    Place = Place / T.getDim(int(I));
  }
  Tensor Element = At.empty() ? T : T.at(At);
  return Axes.empty() ? Element : bind(Element, Axes);
}

/// Return the positions of \p Part in the tensor \p T for the indices \p Axes.
static std::vector<Tensor> getPositions(yo::Kernel K, Tensor T, const Op &Part,
                                        const std::vector<Tensor> &In,
                                        const std::vector<Tensor> &Axes) {
  std::vector<Tensor> At;
  size_t Next = 0;
  auto Number = [&](int64_t N) { return K.getInt(yo::Index, N); };
  for (size_t I = 0; I < Part.Params.size(); I += 4) {
    const int64_t *Item = &Part.Params[I];
    switch (IndexItem(Item[0])) {
    case AtPosition:
      At.push_back(Number(Item[1]));
      if (Item[1] < 0)
        At.back() = K.getSizeValue(T.getDim(int(At.size()) - 1)) + At.back();
      break;
    case AtSlice:
    case AtSliceFrom: {
      Tensor X = Axes[Next++];
      if (Item[2] != 1)
        X = X * Item[2];
      if (Item[0] == AtSliceFrom)
        X = X + In[size_t(Item[1])];
      else if (Item[1])
        X = X + Item[1];
      At.push_back(X);
      break;
    }
    case AtNew:
      ++Next;
      break;
    case AtArray: {
      Tensor Of = In[size_t(Item[1])];
      size_t Rank = size_t(Of.getRank());
      At.push_back(Rank ? Of.at({Axes.data() + Next, Rank}) : Of);
      Next += Rank;
      break;
    }
    }
  }
  return At;
}

/// Return whether \p Part is all of \p Dims.
static bool isWhole(const Op &Part, const Shape &Dims) {
  for (size_t I = 0; I < Dims.Rank; ++I) {
    if (Part.Params.size() != 4 * Dims.Rank || Part.Params[4 * I] != AtSlice ||
        Part.Params[4 * I + 1] || Part.Params[4 * I + 2] != 1 ||
        Part.Params[4 * I + 3] != Dims[I])
      return false;
  }
  return Dims.Rank || Part.Params.empty();
}

static Tensor emitNumber(yo::Kernel K, ElementType Ty, bool IsFloat,
                         int64_t Bits) {
  if (!IsFloat)
    return K.getInt(Ty, Bits);
  return K.getFloat(Ty, std::bit_cast<double>(Bits));
}

Tensor yothon::emit(yo::Kernel K, const Op &What, const std::vector<Tensor> &In,
                    const Info &Out) {
  auto Each = [&](auto Fn) { return forEach(K, In, Out.Dims, Fn); };
  using List = const std::vector<Tensor> &;
  Tensor T;
  switch (What.Kind) {
  case OpKind::Leaf:
    T = In[0];
    break;
  case OpKind::Number:
    T = emitNumber(K, Out.Ty, What.Code == FloatNumber, What.Params[0]);
    break;
  case OpKind::Count:
    T = K.createAxis(What.Params[0]);
    T = bind(T, {T});
    break;
  case OpKind::Unary:
    T = unary(UnaryOp(What.Code), In[0]);
    break;
  case OpKind::Binary:
    T = Each([&](List X) { return binary(BinaryOp(What.Code), X[0], X[1]); });
    break;
  case OpKind::Select:
    T = Each([&](List X) { return select(X[0], X[1], X[2]); });
    break;
  case OpKind::Fma:
    T = Each([&](List X) { return fma(X[0], X[1], X[2]); });
    break;
  case OpKind::Cast:
    T = cast(In[0], Out.Ty);
    break;
  case OpKind::BitCast:
    T = bitCast(In[0], Out.Ty);
    break;
  case OpKind::Reduce:
    T = emitReduce(K, What, In[0]);
    break;
  case OpKind::Product:
    T = emitProduct(K, In[0], In[1], Out.Dims);
    break;
  case OpKind::Index: {
    if (isWhole(What, In[0].getShape())) {
      // Read a single element now, as its memory may change.
      T = In[0].getRank() || Out.Ty.isPosition() ? In[0]
                                                 : bitCast(In[0], Out.Ty);
      break;
    }
    std::vector<Tensor> Axes = createAxes(K, Out.Dims);
    T = In[0].at(getPositions(K, In[0], What, In, Axes));
    if (!Axes.empty())
      T = bind(T, Axes);
    break;
  }
  case OpKind::Permute: {
    std::vector<Tensor> Axes = createAxes(K, Out.Dims), At(Axes.size());
    for (size_t I = 0; I < Axes.size(); ++I)
      At[size_t(What.Params[I])] = Axes[I];
    T = bind(In[0].at(At), Axes);
    break;
  }
  case OpKind::Broadcast:
    T = spread(K, In[0], Out.Dims);
    break;
  case OpKind::Reshape:
    T = emitReshape(K, In[0], Out.Dims);
    break;
  }
  return checked(K, T);
}

void yothon::emitStore(yo::Kernel K, Tensor Place, const Op &Part,
                       const std::vector<Tensor> &In, const Info &Out, Tensor V,
                       const BinaryOp *Update, Tensor Mask) {
  auto Store = [&](Tensor To, Tensor V, Tensor If) {
    if (Update && If)
      updateIf(*Update, If, To, V);
    else if (Update)
      update(*Update, To, V);
    else if (If)
      storeIf(If, To, V);
    else
      store(To, V);
  };
  if (!Update && !Mask && isWhole(Part, Place.getShape()))
    return Store(Place, spread(K, V, Out.Dims), {});
  if (!Place.getRank())
    return Store(Place, V, Mask);
  std::vector<Tensor> Axes = createAxes(K, Out.Dims);
  Tensor To = checked(K, Place.at(getPositions(K, Place, Part, In, Axes)));
  Store(To, checked(K, getElement(K, V, Out.Dims, Axes)),
        Mask ? getElement(K, Mask, Out.Dims, Axes) : Tensor());
}
