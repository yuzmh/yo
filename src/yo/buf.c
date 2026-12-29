/* buf.c - Contexts and buffers.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "core.h"
#include <stdlib.h>
#include <string.h>

/* Contexts.  */

/* The kinds of GPUs.  */
static const struct
{
    const char *name;
    yo_dev_t *(*open) (int i);
    int (*count) (void);
} gpus[] = {
    { "rocm", yo_openrocm, yo_countrocm },
    { "cuda", yo_opencuda, yo_countcuda },
};

#define ngpus (sizeof gpus / sizeof *gpus)

unsigned
yo_count (const char *kind)
{
    if (!kind)
        return 0;

    for (size_t i = 0; i < ngpus; i++)
        if (!strcmp (kind, gpus[i].name))
            return gpus[i].count ();

    return !strcmp (kind, "cpu");
}

/* Open the device NAME for yo_openx, or return NULL.  */
static yo_dev_t *
opendevice (const char *name, unsigned threads)
{
    if (!name)
        return yo_none ("a context needs the name of a device");

    if (!strcmp (name, "cpu"))
        return yo_opencpu (threads);

    for (size_t i = 0; i < ngpus; i++)
    {
        size_t size = strlen (gpus[i].name);
        const char *rest = name + size;
        char *end;

        if (strncmp (name, gpus[i].name, size))
            continue;

        if (!*rest)
            return gpus[i].open (0);

        if (*rest != ':' || rest[1] < '0' || rest[1] > '9')
            continue;

        unsigned long number = strtoul (rest + 1, &end, 10);

        if (!*end && number < 1024)
            return gpus[i].open (number);
    }

    return yo_none ("there is no device \"%s\"; use \"cpu\", \"rocm:0\" or "
                    "\"cuda:0\"",
                    name);
}

yo_ctx_t *
yo_openx (const char *name, unsigned threads, unsigned flags)
{
    yo_dev_t *dev = opendevice (name, threads);

    if (!dev)
        return NULL;

    yo_ctx_t *c = calloc (1, sizeof *c);

    if (!c)
    {
        dev->ops->close (dev);

        return yo_none ("there is no memory for a context");
    }

    yo_target_t *t = &dev->target;

    t->hash = yo_hash (t->triple, strlen (t->triple)) * 3
              + yo_hash (t->cpu, strlen (t->cpu)) * 5
              + yo_hash (t->features, strlen (t->features)) * 7
              + yo_hash (dev->info.chip, strlen (dev->info.chip)) * 11
              + t->vectormath;

    c->dev = dev;
    c->epoch = 1;
    c->nocache = flags & yo_nocache;
    c->istimed = yo_flag ("YO_TIME");

    return c;
}

/* Free the arena of C.  The next launch that needs one gets a new one.  */
static void
freearena (yo_ctx_t *c)
{
    yo_devfree (c->dev, c->arena, c->arenasize);
    c->arena = NULL;
    c->arenasize = 0;
    c->epoch++;
}

void
yo_close (yo_ctx_t *c)
{
    if (!c)
        return;

    yo_dev_t *d = c->dev;

    d->ops->sync (d);

    while (c->kerns)
        yo_kfree (c->kerns);

    while (c->bufs)
        yo_buffree (c->bufs);

    if (c->ir)
        yo_irfree (c);

    freearena (c);
    yo_devshrink (d, 0);
    free (d->spare);
    d->ops->close (d);
    free (c);
}

int
yo_sync (yo_ctx_t *c)
{
    return c->dev->ops->sync (c->dev);
}

int
yo_idle (yo_ctx_t *c)
{
    return !c->dev->ops->idle || c->dev->ops->idle (c->dev);
}

void
yo_trim (yo_ctx_t *c)
{
    /* The next launch gets a new arena.  */
    freearena (c);
    yo_devshrink (c->dev, 0);
}

const yo_info_t *
yo_device (const yo_ctx_t *c)
{
    return &c->dev->info;
}

size_t
yo_memused (const yo_ctx_t *c)
{
    size_t size = c->dev->used + c->dev->kept;

    for (yo_prog_t *p = c->progs; p; p = p->next)
        size += p->image->size;

    return size;
}

int
yo_supports (yo_ctx_t *c, yo_type_t type)
{
    return yo_typebits (type) && yo_typeok (c, type);
}

void *
yo_queue (yo_ctx_t *c)
{
    return c->dev->ops->queue ? c->dev->ops->queue (c->dev) : NULL;
}

/* Buffers.  */

/* Return a buffer without memory, or NULL.  */
static yo_buf_t *
newbuf (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape)
{
    if (rank < 0 || rank > yo_maxrank)
        return yo_none ("a buffer has 0 to %d dimensions", yo_maxrank);

    if (!yo_typebits (type))
        return yo_none ("a buffer needs a valid type");

    for (int i = 0; i < rank; i++)
        if (shape[i] < 1)
            return yo_none ("dimension %d of a buffer is less than 1", i);

    size_t size = yo_shapesize (type, rank, shape);

    if (!size)
        return yo_none ("the buffer is too large");

    yo_buf_t *b = malloc (sizeof *b + rank * sizeof *shape);

    if (!b)
        return yo_none ("there is no memory for a buffer");

    *b = (yo_buf_t){
        .c = c, .next = c->bufs, .size = size, .type = type, .rank = rank
    };

    for (int i = 0; i < rank; i++)
        b->dims[i] = shape[i];

    if (c->bufs)
        c->bufs->prev = b;

    return c->bufs = b;
}

yo_buf_t *
yo_bufnewv (yo_ctx_t *c, yo_type_t type, int rank, const int64_t *shape)
{
    yo_buf_t *b = newbuf (c, type, rank, shape);

    if (!b)
        return NULL;

    b->ptr = yo_devnew (c->dev, b->size);
    b->isown = true;

    if (b->ptr)
        return b;

    yo_fail ("there is no memory for a buffer of %zu bytes", b->size);
    yo_buffree (b);

    return NULL;
}

yo_buf_t *
yo_bufwrapv (yo_ctx_t *c, void *ptr, yo_type_t type, int rank,
             const int64_t *shape)
{
    uintptr_t at = (uintptr_t)ptr;

    if (!at || at % yo_align)
        return yo_none ("the memory of a buffer has to be aligned to %d bytes",
                        yo_align);

    yo_buf_t *b = newbuf (c, type, rank, shape);

    if (b)
        b->ptr = ptr;

    return b;
}

yo_buf_t *
yo_bufsub (yo_buf_t *b, int64_t first, int64_t count)
{
    if (!b || !b->rank)
        return yo_none ("a part needs a buffer with a dimension");

    if (first < 0 || count < 1 || first > b->dims[0]
        || count > b->dims[0] - first)
        return yo_none ("the part reaches out of the %" PRId64 " rows",
                        b->dims[0]);

    /* This does not overflow, as the whole buffer has more bits.  */
    uint64_t bits = yo_typebits (b->type) * first;
    int64_t shape[yo_maxrank] = { count };

    for (int i = 1; i < b->rank; i++)
        bits *= shape[i] = b->dims[i];

    if (bits % (8 * yo_align))
        return yo_none ("a part has to begin at a multiple of %d bytes",
                        yo_align);

    yo_buf_t *part = newbuf (b->c, b->type, b->rank, shape);

    if (part)
        part->ptr = b->ptr + bits / 8;

    return part;
}

yo_buf_t *
yo_bufviewv (yo_buf_t *b, size_t at, yo_type_t type, int rank,
             const int64_t *shape)
{
    if (!b)
        return yo_none ("a view needs a buffer");

    if (at % yo_align)
        return yo_none ("a view has to begin at a multiple of %d bytes",
                        yo_align);

    yo_buf_t *view = newbuf (b->c, type, rank, shape);

    if (!view)
        return NULL;

    if (at > b->size || view->size > b->size - at)
    {
        yo_fail ("the view reaches out of the %zu bytes", b->size);
        yo_buffree (view);

        return NULL;
    }

    view->ptr = b->ptr + at;

    return view;
}

void
yo_buffree (yo_buf_t *b)
{
    if (!b)
        return;

    *(b->prev ? &b->prev->next : &b->c->bufs) = b->next;

    if (b->next)
        b->next->prev = b->prev;

    if (b->isown)
        yo_devfree (b->c->dev, b->ptr, b->size);

    b->c->epoch++;
    free (b);
}

/* Check that B has SIZE bytes from the byte AT on, and that PTR is there for
   them.  */
static int
checkpart (const yo_buf_t *b, size_t at, size_t size, const void *ptr)
{
    if (!b || !ptr)
        return yo_fail ("a copy needs a buffer and memory, but one is null");

    if (at > b->size || size > b->size - at)
        return yo_fail ("%zu bytes from byte %zu are more than the %zu bytes "
                        "of the buffer",
                        size, at, b->size);

    return 0;
}

int
yo_bufwrite (yo_buf_t *b, size_t at, const void *from, size_t size)
{
    if (checkpart (b, at, size, from))
        return -1;

    return b->c->dev->ops->write (b->c->dev, b->ptr + at, from, size);
}

int
yo_bufread (yo_buf_t *b, size_t at, void *to, size_t size)
{
    if (checkpart (b, at, size, to))
        return -1;

    return b->c->dev->ops->read (b->c->dev, to, b->ptr + at, size);
}

int
yo_bufcopy (yo_buf_t *b, size_t at, yo_buf_t *from, size_t fromat, size_t size)
{
    if (checkpart (b, at, size, from) || checkpart (from, fromat, size, b))
        return -1;

    if (from->c != b->c)
        return yo_fail ("a copy needs buffers of one context");

    const char *source = from->ptr + fromat;
    char *to = b->ptr + at;

    if (!size)
        return 0;

    if (to < source + size && source < to + size)
        return yo_fail ("the parts of a copy overlap");

    return b->c->dev->ops->copy (b->c->dev, to, source, size);
}

int
yo_buffill (yo_buf_t *b, uint8_t byte)
{
    if (!b)
        return yo_fail ("the buffer is null");

    return b->c->dev->ops->fill (b->c->dev, b->ptr, byte, b->size);
}

void *
yo_bufptr (const yo_buf_t *b)
{
    return b->ptr;
}

void *
yo_bufdata (const yo_buf_t *b)
{
    return b->c->dev->target.isgpu ? NULL : b->ptr;
}

yo_ctx_t *
yo_bufctx (const yo_buf_t *b)
{
    return b->c;
}

size_t
yo_bufsize (const yo_buf_t *b)
{
    return b->size;
}

int64_t
yo_bufcount (const yo_buf_t *b)
{
    int64_t count = 1;

    for (int i = 0; i < b->rank; i++)
        count *= b->dims[i];

    return count;
}

yo_type_t
yo_buftype (const yo_buf_t *b)
{
    return b->type;
}

int
yo_bufrank (const yo_buf_t *b)
{
    return b->rank;
}

int64_t
yo_bufdim (const yo_buf_t *b, int i)
{
    return i >= 0 && i < b->rank ? b->dims[i] : -1;
}
