//! Conversions between integer widths, and of Booleans.

use yo_rule::rules;

rules! {
    use crate::lang;
    /// Extensions, truncations and what moves through them.
    pub static CAST;

    // Conversions of conversions, and of numbers without sign.
    zext(zext(x)) => zext(x);
    sext(sext(x)) => sext(x);
    trunc(trunc(x)) => trunc(x);
    sext(x) if 0 <=s x => zext(x);

    for (ext, add) in [(zext, +), (sext, +u)] {
        // Widening and cutting again.
        trunc(ext(x)) if |x| == |root| => x;
        trunc(ext(x)) if |x| < |root| => ext(x);
        trunc(ext(x)) if |root| < |x| => trunc(x);

        // Narrow arithmetic where only the lower bits matter.
        for (o, own) in [(+, add), (-, -u), (*, *), (&, &), (|, |), (^, ^)] {
            trunc(ext(x) o ext(y)) if |x| == |root|, |y| == |root| => x own y;
        }

        for o in [+, *, &, |, ^] {
            trunc(ext(x) o C) if |x| == |root| => x o trunc.x(C);
        }

        // Logic in the narrow type.
        for o in [&, |, ^] {
            ext(x) o ext(y) if |x| == |y| => ext(x o y);
        }

        // Equality of extended values, and with constants that the narrow type has.
        for e in [==, !=] {
            ext(x) e ext(y) if |x| == |y| => x e y;
            ext(x) e C if ext.C(trunc.x(C)) == C => x e trunc.x(C);
        }
    }

    // Cutting and widening again.
    zext(t @ trunc(x)) if |x| == |root| => x & -1 >> |x| - |t|;
    sext(t @ trunc(x)) if |x| == |root|, -(1 << |t| - 1) <=s x, x <s 1 << |t| - 1 => x;

    // Order and choices in the narrow type.
    for (ext, s) in [(zext, u), (sext, s)] {
        min.s(ext(x), ext(y)) if |x| == |y| => ext(min.s(x, y));
        max.s(ext(x), ext(y)) if |x| == |y| => ext(max.s(x, y));
        ext(x) <s ext(y) if |x| == |y| => x <s y;
        ext(x) <=s ext(y) if |x| == |y| => x <=s y;
        ext(x) <s C if ext.C(trunc.x(C)) == C => x <s trunc.x(C);
        C <s ext(x) if ext.C(trunc.x(C)) == C => trunc.x(C) <s x;
    }

    c ? zext(x) : zext(y) if |x| == |y| => zext(c ? x : y);

    // Choices between constants, and the way back.
    c ? 1 : 0 if 1 < |root| => zext(c);
    c ? -1 : 0 if 1 < |root| => sext(c);
    trunc(x) if |root| == 1, x <= 1 => x != 0;

    // Arithmetic with Booleans as numbers.
    zext(c) * x if |c| == 1 => c ? x : 0;
    sext(c) & x if |c| == 1 => c ? x : 0;
    sext(c) | x if |c| == 1 => c ? -1 : x;
    x + sext(c) if |c| == 1 => x -s zext(c);
    x - sext(c) if |c| == 1 => x +s zext(c);
    -zext(c) if |c| == 1 => sext(c);
    -sext(c) if |c| == 1 => zext(c);
    ~sext(c) if |c| == 1 => sext(!c);

    // The sign as a number.
    zext(x <s 0) if |x| == |root| => x >> |x| - 1;
    sext(x <s 0) if |x| == |root| => x >>s |x| - 1;
}
