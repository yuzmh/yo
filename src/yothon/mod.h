/* mod.h - What the native parts of yothon share.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

     mod.c     the module
     dev.c     devices, and data from Python
     arr.c     arrays: operators, keys and buffers
     graph.c   arrays that are computed when they are needed
     emit.c    operations as parts of a kernel
     kern.c      kernels, and what builds them

   Functions that return an int return -1 after they set an error of Python, and
   those that return a pointer NULL.  */

#ifndef YOTHON_MOD_H
#define YOTHON_MOD_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdbool.h>
#include <yo.h>

typedef struct fact fact_t;
typedef struct item item_t;
typedef struct op op_t;
typedef struct node node_t;
typedef struct device device_t;
typedef struct arr arr_t;
typedef struct form form_t;
typedef struct trace trace_t;

/* Raise an error of a type, with a text like that of printf, and give -1.  */
#define fail(...) (PyErr_Format (__VA_ARGS__), -1)

/* What is known about a value without its elements.  */
struct fact
{
    yo_type_t type;
    int rank;
    int64_t dims[yo_maxrank];
};

/* The position that a view reads in one dimension of its source: BASE, plus
   STEP times the axis AXIS of the view, plus an element of the input IN if this
   is not 0.  The axes of such an input are those of the view from AXIS on.  */
struct item
{
    int64_t base, step;
    int32_t axis, in;
};

enum opkind
{
    opleaf,  /* The elements are in memory.  */
    opnum,   /* One number, whose bits are NUM.  The code is a numkind.  */
    opcount, /* The numbers below NUM.  */
    opunary, /* The code is a yo_unop_t.  */
    opbinary,
    opselect,
    opfma,
    opcast,
    opbits,
    opreduce, /* NUM has a bit for each axis that goes away.  */
    opview,   /* Has an item for each dimension of the source.  */
    opcall    /* Runs the compiled kernel OWNER, whose number is NUM.  */
};

/* A position is likely to change from one run to the next, so it is never a
   constant of the compiled code.  */
enum numkind
{
    numint,
    numreal,
    numpos /* A position, or the bits of a number for a call.  */
};

/* An operation, and what it gives.  */
struct op
{
    uint8_t kind, code, nitems;
    int64_t num;
    item_t *items;
    fact_t out;
};

/* An array that is in memory, or that can be computed from others.  It never
   changes while more than one array or node uses it.  */
struct node
{
    op_t op;
    int refs, count;
    unsigned depth; /* The most operations in a row that have to run.  */
    int64_t most;   /* The elements of the largest array that it needs.  */

    /* The number and the value of this node in the program that is built now,
       which VISIT tells.  */
    unsigned place;
    yo_val_t val;
    uint64_t visit;
    node_t *next;

    yo_buf_t *buf;
    PyObject *dev;   /* NULL if only numbers are used.  */
    PyObject *owner; /* Has the memory, if this is not of Yo, or the kernel.  */

    /* For a leaf, the one whose memory it shares.  For a call, what the kernel
       gets: arrays, and then numbers.  */
    node_t *in[];
};

/* The bits of a number.  */
union word
{
    int64_t i;
    double r;
};

typedef union word word_t;

/* An open device, with the kernels that computed graphs so far.  */
struct device
{
    PyObject_HEAD yo_ctx_t *ctx;
    PyObject *name, *kernels;
};

/* An array, or a value of the open kernel, which has no node.  */
struct arr
{
    PyObject_HEAD node_t *node;
    yo_val_t val;
    unsigned trace; /* The kernel of the value.  */
    int64_t size;   /* The dynamic length that this is, or 0.  */
    bool isplace;   /* Whether it is memory of the kernel.  */

    /* If this is an element of such memory: the memory, and the key.  OPERAND
       is that of the last += or similar.  If the result is stored to the same
       element, it becomes an update.  */
    yo_binop_t update;
    PyObject *home, *key, *operand;
};

/* A compiled kernel.  For each argument of a call, TYPES has 0 for an array, or
   the type of a number.  */
struct form
{
    PyObject_VAR_HEAD yo_kern_t *kern;
    yo_buf_t *bits; /* The numbers.  */
    PyObject *dev;  /* NULL if the device owns the kernel.  */
    PyObject *caps; /* Arrays that the body used though they are no arguments.*/
    int64_t id;     /* No other kernel has this number.  */
    int nouts;      /* How many new arrays it returns.  */
    int nnums;      /* How many of the arguments are numbers.  */
    unsigned cost;  /* About how many operations it has.  */
    bool isone;     /* Whether it returns one instead of a tuple.  */
    bool canwait;   /* Whether it can become a part of another kernel.  */
    bool iswide;    /* Whether it may read an element more than once.  */
    yo_type_t types[];
};

/* The kernel to which operations are added now.  */
struct trace
{
    yo_kern_t *kern; /* NULL if there is none.  */
    PyObject *dev, *caps;
    unsigned id;
    unsigned cost; /* How many values it has.  */
    bool iswide;   /* As in a form.  */
    bool hasvars;  /* No arguments can follow.  */
    bool isleft;   /* A condition has ended that may get another block.  */
};

extern trace_t now;
extern PyTypeObject *devtype, *arrtype;

/* Return O as a device, without a check.  */
static inline device_t *
asdev (void *o)
{
    return o;
}

/* Return O as an array, without a check.  */
static inline arr_t *
asarr (void *o)
{
    return o;
}

/* Return whether O is an array.  */
static inline bool
isarr (PyObject *o)
{
    return Py_IS_TYPE (o, arrtype);
}

/* Return whether O is a number of Python.  */
static inline bool
isnumber (PyObject *o)
{
    return PyFloat_Check (o) || PyLong_Check (o);
}

/* Return whether TYPE has numbers with a fraction.  */
static inline bool
isfloat (yo_type_t type)
{
    return type >> 24 > 2 && type != yo_index;
}

/* mod.c  */
void *yofail (void);
int samedev (PyObject *a, PyObject *b);
PyTypeObject *newtype (PyObject *module, PyType_Spec *spec);
int tosize (PyObject *o, void *size);
int toshape (PyObject *o, void *fact);
PyObject *fromshape (const fact_t *fact);

/* dev.c  */
int adddev (PyObject *module);
PyObject *fromdata (PyObject *o, PyObject *dev, yo_type_t type);

/* arr.c  */
int addarr (PyObject *module);
PyObject *newarr (node_t *n);
PyObject *newval (yo_val_t v);
PyObject *newplace (yo_val_t v);
PyObject *newlen (int64_t size);
int getfact (PyObject *o, fact_t *fact);
node_t *tomemory (PyObject *o);
yo_type_t numtype (PyObject *o, yo_type_t other);
int tobits (PyObject *o, yo_type_t type, int64_t *bits);
PyObject *tovalue (PyObject *o, PyObject *dev, yo_type_t type);
PyObject *apply (op_t *op, int count, PyObject **in);
PyObject *cast (PyObject *v, yo_type_t type);

/* graph.c  */
node_t *newleaf (PyObject *dev, const fact_t *fact, yo_buf_t *buf,
                 node_t *whole);
node_t *newmem (PyObject *dev, const fact_t *fact);
node_t *newnode (const op_t *op, int count, PyObject *const *in);
void nodefree (node_t *n);
int evaluate (node_t *n);
int computeto (node_t *n, yo_buf_t *to);
bool issole (const node_t *n);
int assign (const op_t *part, int count, PyObject *const *in, PyObject *v);
int makeown (arr_t *a);

/* emit.c  */
int extend (fact_t *fact, const fact_t *other);
int infer (op_t *op, int count, const fact_t *in);
yo_val_t emit (yo_kern_t *f, const op_t *op, int count, const yo_val_t *in);
void emitstore (yo_kern_t *f, const op_t *part, const yo_val_t *in, int code,
                yo_val_t v, yo_val_t mask);

/* kern.c  */
int addkern (PyObject *module);
yo_kern_t *opened (void);
int toval (PyObject *o, yo_val_t *v);
PyObject *newform (yo_kern_t *kern, int count);
form_t *asform (void *o);
int launchform (form_t *form, int n, yo_buf_t **bufs, const int64_t *bits,
                int nouts, yo_buf_t *const *outs);

#endif /* YOTHON_MOD_H */
