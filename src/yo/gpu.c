/* gpu.c - A GPU as a device, with the functions of its driver.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "gpu.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define piecesize ((size_t)2 << 20)

/* A flag of both drivers: an event does not measure the time.  */
#define plainevent 2

void
yo_gpufind (void *library, const char *name, void *at, char error[512])
{
    void *found = dlsym (library, name);

    if (!found)
        snprintf (error, 512, "this version has no %s", name);

    memcpy (at, &found, sizeof found);
}

int
yo_gpucheck (const yo_gpuapi_t *api, int code, const char *what)
{
    if (!code)
        return 0;

    const char *text = api->errortext (code);

    return yo_fail ("%s cannot %s: %s", api->name, what,
                    text ? text : "unknown error");
}

/* Fail unless CODE, which the driver of G returned, is 0.  */
static int
check (const yo_gpu_t *g, int code, const char *what)
{
    return yo_gpucheck (g->api, code, what);
}

/* Make G the current GPU of this thread, and return the old one for leave.  */
static intptr_t
enter (const yo_gpu_t *g)
{
    return g->api->enter (g);
}

/* Undo an enter that returned OLD, and return RESULT.  */
static int
leave (const yo_gpu_t *g, intptr_t old, int result)
{
    if (old != -1)
        g->api->leave (old);

    return result;
}

/* Free all pieces of Q.  */
static void
closering (yo_gpu_t *g, yo_ring_t *q)
{
    for (int i = 0; i < yo_numpieces; i++)
    {
        if (q->events[i])
            g->api->freeevent (q->events[i]);

        if (q->pieces[i])
            g->api->hostfree (q->pieces[i]);
    }
}

/* Note that the work so far uses piece I.  */
static int
mark (yo_gpu_t *g, yo_ring_t *q, size_t i)
{
    q->busy[i] = true;

    return check (g, g->api->record (q->events[i], g->stream), "mark a copy");
}

/* Wait until the GPU does not use piece I any more.  */
static int
finish (yo_gpu_t *g, yo_ring_t *q, size_t i)
{
    if (!q->busy[i])
        return 0;

    q->busy[i] = false;

    return check (g, g->api->syncevent (q->events[i]), "finish earlier work");
}

/* Return piece I of Q when the GPU does not use it, or NULL.  */
static char *
piece (yo_gpu_t *g, yo_ring_t *q, size_t i)
{
    void *bytes = NULL;

    if (q->pieces[i])
        return finish (g, q, i) ? NULL : q->pieces[i];

    if ((!q->events[i]
         && check (g, g->api->newevent (&q->events[i], plainevent),
                   "create an event"))
        || check (g, g->api->hostmalloc (&bytes, piecesize, 0),
                  "reserve memory for copies"))
        return NULL;

    return q->pieces[i] = bytes;
}

/* Return SIZE bytes of the GPU, or NULL.  */
static void *
gpunewmem (yo_dev_t *d, size_t size)
{
    yo_gpu_t *g = d->driver;
    void *ptr = NULL;
    intptr_t old = enter (g);

    return leave (g, old, g->api->malloc (&ptr, size)) ? NULL : ptr;
}

/* Free memory of gpunewmem.  The GPU must not use it any more.  */
static void
gpufreemem (yo_dev_t *d, void *ptr, size_t size)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    leave (g, old, g->api->free (ptr));
}

/* Send at most a piece, and set SIZE to what was sent.  */
static int
sendpiece (yo_gpu_t *g, char *restrict to, const char *restrict from,
           size_t *restrict size)
{
    if (g->taken == piecesize)
    {
        if (mark (g, &g->up, g->now))
            return -1;

        g->now = (g->now + 1) % yo_numpieces;
        g->taken = 0;
    }

    char *room = piece (g, &g->up, g->now);

    if (!room)
        return -1;

    room += g->taken;

    if (*size > piecesize - g->taken)
        *size = piecesize - g->taken;

    g->taken += yo_roundup (*size, 64);
    memcpy (room, from, *size);

    return check (g, g->api->upload (to, room, *size, g->stream),
                  "copy to the GPU");
}

/* Copy SIZE bytes from the host to the GPU.  FROM can change after this.  */
static int
gpuwrite (yo_dev_t *d, void *restrict to, const void *restrict from,
          size_t size)
{
    yo_gpu_t *g = d->driver;
    const char *source = from;
    char *target = to;
    intptr_t old = enter (g), bad = 0;

    for (size_t done = 0, part; done < size && !bad; done += part)
    {
        part = size - done;
        bad = sendpiece (g, target + done, source + done, &part);
    }

    return leave (g, old, bad);
}

/* Wait for all work, and fail if some of it failed.  */
static int
gpusync (yo_dev_t *d)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);
    int code = g->api->syncstream (g->stream);

    if (!code && g->api->failure)
        code = g->api->failure ();

    return leave (g, old, check (g, code, "finish a launch"));
}

/* Return the smaller one of A and B.  */
static size_t
least (size_t a, size_t b)
{
    return a < b ? a : b;
}

/* Copy SIZE bytes from the GPU to the host, and wait for them.  */
static int
gpuread (yo_dev_t *d, void *restrict to, const void *restrict from, size_t size)
{
    yo_gpu_t *g = d->driver;
    yo_ring_t *q = &g->down;
    const char *source = from;
    char *target = to;
    size_t sent = 0;
    intptr_t old = enter (g), bad = 0;

    for (size_t done = 0; done < size && !bad; done += piecesize)
    {
        /* Keep the GPU busy with all pieces.  */
        for (; sent < size && sent < done + yo_numpieces * piecesize && !bad;
             sent += piecesize)
        {
            size_t i = sent / piecesize % yo_numpieces;
            char *room = piece (g, q, i);

            bad = !room
                  || check (g,
                            g->api->download (room, source + sent,
                                              least (piecesize, size - sent),
                                              g->stream),
                            "copy from the GPU")
                  || mark (g, q, i);
        }

        size_t i = done / piecesize % yo_numpieces;

        bad = bad || finish (g, q, i);

        if (!bad)
            memcpy (target + done, q->pieces[i],
                    least (piecesize, size - done));
    }

    /* This tells whether a launch failed.  */
    return leave (g, old, bad) ? -1 : gpusync (d);
}

/* Copy SIZE bytes on the GPU.  */
static int
gpucopy (yo_dev_t *d, void *restrict to, const void *restrict from, size_t size)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    return leave (
        g, old,
        check (g, g->api->copy (to, from, size, g->stream), "copy on the GPU"));
}

/* Set SIZE bytes on the GPU to BYTE.  */
static int
gpufill (yo_dev_t *d, void *to, uint8_t byte, size_t size)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    return leave (g, old,
                  check (g, g->api->fill (to, byte, size, g->stream),
                         "fill memory of the GPU"));
}

/* Return 1 if the GPU has done all work, and 0 if not.  */
static int
gpuidle (yo_dev_t *d)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    return leave (g, old, !g->api->askstream (g->stream));
}

/* Return the stream of all work.  */
static void *
gpuqueue (yo_dev_t *d)
{
    yo_gpu_t *g = d->driver;

    return g->stream;
}

/* Unload CODE, also if only a part of it was loaded.  */
static void
gpufreecode (yo_dev_t *d, yo_code_t *code)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    /* The GPU may still run a step.  */
    g->api->syncstream (g->stream);

    if (code->library)
        g->api->freemodule (code->library);

    leave (g, old, 0);
    free (code);
}

/* Load the code of IMAGE, and find its steps.  Return NULL after an error.  */
static yo_code_t *
gpunewcode (yo_dev_t *d, const yo_image_t *image)
{
    yo_gpu_t *g = d->driver;
    yo_code_t *code
        = calloc (1, sizeof *code + image->nsteps * sizeof *code->steps);

    if (!code)
        return yo_none ("there is no memory for a kernel");

    intptr_t old = enter (g);

    int bad = check (
        g, g->api->loadmodule (&code->library, yo_get (image, yo_partcode)),
        "load a kernel");

    for (uint32_t i = 0; i < image->nsteps && !bad; i++)
    {
        char name[16];

        snprintf (name, sizeof name, "step%u", i);
        bad = check (
            g,
            g->api->getfunction (&code->steps[i].kernel, code->library, name),
            "find a step of a kernel");
    }

    if (!leave (g, old, bad))
        return code;

    gpufreecode (d, code);

    return NULL;
}

/* Launch the step of C with ARGS, one work item for each unit.  */
static int
gpurun (yo_dev_t *d, yo_code_t *code, const yo_cmd_t *c, yo_word_t *args)
{
    yo_gpu_t *g = d->driver;
    void *kernel = code->steps[c->a].kernel;
    size_t size = (c->nslots + c->nnums) * sizeof *args;

    if (c->size < 1)
        return 0;

    if (c->size > UINT32_MAX - yo_groupsize)
        return yo_fail ("a step has %" PRId64 " units, which are too many for "
                        "the GPU",
                        c->size);

    unsigned groups = (c->size + yo_groupsize - 1) / yo_groupsize;
    unsigned items = least (c->size, yo_groupsize);

    /* Pairs of a name and a value: 1 is the memory with the arguments, which
       the driver copies, and 2 is its size.  */
    void *extra[] = { (void *)1, args, (void *)2, &size, g->api->end };
    intptr_t old = enter (g);

    return leave (g, old,
                  check (g,
                         g->api->launch (kernel, groups, 1, 1, items, 1, 1, 0,
                                         g->stream, NULL, extra),
                         "launch a kernel"));
}

/* Return the code of FILES as one file.  */
static char *
gpulink (yo_dev_t *d, int count, const yo_block_t *files, size_t *size)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);
    char *out = g->api->link (g, count, files, size);

    leave (g, old, 0);

    return out;
}

/* Errors have no meaning here: the GPU is lost then, and so is its memory.  */
static void
gpuclose (yo_dev_t *d)
{
    yo_gpu_t *g = d->driver;
    intptr_t old = enter (g);

    if (g->stream)
        g->api->syncstream (g->stream);

    closering (g, &g->up);
    closering (g, &g->down);

    if (g->stream)
        g->api->freestream (g->stream);

    leave (g, old, 0);

    if (g->api->close)
        g->api->close (g);

    free (g);
}

static const yo_devops_t ops = {
    .close = gpuclose,
    .newmem = gpunewmem,
    .freemem = gpufreemem,
    .write = gpuwrite,
    .read = gpuread,
    .copy = gpucopy,
    .fill = gpufill,
    .sync = gpusync,
    .idle = gpuidle,
    .queue = gpuqueue,
    .newcode = gpunewcode,
    .freecode = gpufreecode,
    .run = gpurun,
    .link = gpulink,
};

yo_dev_t *
yo_gpuopen (const yo_gpuapi_t *api, int i, int (*describe) (yo_gpu_t *g))
{
    if (i >= api->count)
        return yo_none ("there is no GPU number %d; this computer has %d, "
                        "counted from 0",
                        i, api->count);

    yo_gpu_t *g = calloc (1, sizeof *g);

    if (!g)
        return yo_none ("there is no memory for a context");

    g->i = i;
    g->api = api;
    g->d.ops = &ops;
    g->d.driver = g;
    g->d.keepmost = SIZE_MAX;
    g->d.target.cpu = g->cpu;
    g->d.target.features = g->features;
    g->d.target.isgpu = true;
    g->d.info.isgpu = 1;

    /* This also sets the context, without which nothing can be entered.  */
    if (describe (g))
    {
        if (api->close)
            api->close (g);

        free (g);

        return NULL;
    }

    if (api->totalmem (&g->d.info.memory, g->i))
        g->d.info.memory = 0;

    intptr_t old = enter (g);
    int bad = check (g, api->newstream (&g->stream, 0), "create a stream");

    leave (g, old, 0);

    if (!bad)
        return &g->d;

    gpuclose (&g->d);

    return NULL;
}
