/* gpu.h - What the drivers of all GPUs have in common.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   HIP of AMD was made after the driver of NVIDIA, so most functions of both do
   the same with the same arguments.  gpu.c works with these.  Each of rocm.c
   and cuda.c finds them, describes its GPUs, and links kernels.  */

#ifndef YO_GPU_H
#define YO_GPU_H

#include "core.h"

typedef struct yo_gpuapi yo_gpuapi_t;
typedef struct yo_ring yo_ring_t;
typedef struct yo_gpu yo_gpu_t;

/* A driver.  Its functions return 0, or the code of an error.  */
struct yo_gpuapi
{
    int (*init) (unsigned flags);
    int (*devicecount) (int *count);
    int (*attribute) (int *value, int which, int i);
    int (*totalmem) (size_t *bytes, int i);

    int (*malloc) (void **ptr, size_t size);
    int (*free) (void *ptr);
    int (*hostmalloc) (void **ptr, size_t size, unsigned flags);
    int (*hostfree) (void *ptr);

    int (*upload) (void *restrict to, const void *restrict from, size_t size,
                   void *stream);
    int (*download) (void *restrict to, const void *restrict from, size_t size,
                     void *stream);
    int (*copy) (void *restrict to, const void *restrict from, size_t size,
                 void *stream);
    int (*fill) (void *to, int byte, size_t size, void *stream);

    int (*newstream) (void **stream, unsigned flags);
    int (*freestream) (void *stream);
    int (*syncstream) (void *stream);
    int (*askstream) (void *stream);

    int (*newevent) (void **event, unsigned flags);
    int (*freeevent) (void *event);
    int (*record) (void *event, void *stream);
    int (*syncevent) (void *event);

    int (*loadmodule) (void **module, const void *bytes);
    int (*freemodule) (void *module);
    int (*getfunction) (void **function, void *module, const char *name);
    int (*launch) (void *function, unsigned groupsx, unsigned groupsy,
                   unsigned groupsz, unsigned itemsx, unsigned itemsy,
                   unsigned itemsz, unsigned shared, void *stream, void **args,
                   void **extra);

    /* What Yo adds: the name of the driver, the text of an error, and what ends
       the list EXTRA of a launch.  */
    const char *name;
    const char *(*errortext) (int code);
    void *end;

    /* Make G the current GPU of this thread, as most functions need it, and
       return the old one for leave, or -1 if nothing has to be undone.  Other
       parts of the process may use the driver too.  */
    intptr_t (*enter) (const yo_gpu_t *g);
    void (*leave) (intptr_t old);

    /* Return the error of a launch that failed, or 0, if syncstream does not
       tell.  Or this is NULL.  */
    int (*failure) (void);

    /* Free what the context of G needs, or this is NULL.  */
    void (*close) (yo_gpu_t *g);

    /* Link the COUNT files FILES.  Return the result of SIZE bytes, which the
       caller frees, or NULL after an error.  */
    char *(*link) (yo_gpu_t *g, int count, const yo_block_t *files,
                   size_t *size);

    int count; /* The number of GPUs.  */
    char error[512];
};

/* Copies go through memory of the host that the system cannot move, since the
   GPU is slow with other memory.  It is a row of pieces that are used in
   turns: while the GPU copies some, the host works with another.  Such memory
   takes long to reserve, so each piece is made when it is first used.  */
#define yo_numpieces 4

struct yo_ring
{
    char *pieces[yo_numpieces];
    void *events[yo_numpieces];
    bool busy[yo_numpieces];
};

struct yo_gpu
{
    yo_dev_t d;
    const yo_gpuapi_t *api;
    int i, wave;
    void *context, *stream;
    yo_ring_t up, down;

    /* The piece of UP that is filled now, and how much of it is taken.  */
    size_t now, taken;

    char cpu[64], features[128];
};

/* Set the function AT to NAME of LIBRARY, or set ERROR.  */
void yo_gpufind (void *library, const char *name, void *at, char error[512]);

/* Fail with the text of the driver unless CODE is 0.  */
int yo_gpucheck (const yo_gpuapi_t *api, int code, const char *what);

/* Open GPU number I of API, for which DESCRIBE sets the target and the
   information.  Return NULL after an error.  */
yo_dev_t *yo_gpuopen (const yo_gpuapi_t *api, int i,
                      int (*describe) (yo_gpu_t *g));

#endif
