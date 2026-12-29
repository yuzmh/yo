/* cache.cc - The files of compiled kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>

/* The folder of a test, and the only file in it.  */
static char home[64], file[PATH_MAX];

/* Use a new folder for the cache, or end the program.  */
static void
enter ()
{
    strcpy (home, "/tmp/yo-cache.XXXXXX");

    if (!mkdtemp (home))
    {
        perror ("mkdtemp");
        exit (1);
    }

    setenv ("YO_HOME", home, 1);
    unsetenv ("YO_CACHE");
}

/* Return the number of kernels in the folder, and note the name of the
   last.  */
static int
files ()
{
    DIR *dir = opendir (home);
    struct dirent *item;
    int count = 0;

    while (dir && (item = readdir (dir)))
    {
        if (strncmp (item->d_name, "llvmcache-", 10))
            continue;

        snprintf (file, sizeof file, "%s/%s", home, item->d_name);
        count++;
    }

    if (dir)
        closedir (dir);

    return count;
}

/* Remove the folder and its files.  */
static void
leave ()
{
    while (files ())
        unlink (file);

    snprintf (file, sizeof file, "%s/llvmcache.timestamp", home);
    unlink (file);
    CHECK (!rmdir (home));
}

/* Compute 3 x + PLUS in a new context.  Return whether it is right.  */
static bool
works (int32_t plus)
{
    constexpr int n = 9;
    yo_ctx_t *c = yo_open (device);
    yo_kern_t *f = yo_kernel (c, nullptr);
    val_t x = arg (f, yo_i32, { n });

    yo_buf_t *b = bufnew (c, yo_i32, { n });

    int32_t a[n];

    for (int i = 0; i < n; i++)
        a[i] = i;

    store (x, x * x.num (3) + x.num (plus));

    bool good = b && bufput (b, a) && launch (f, { b }) && bufget (b, a);

    if (!good)
        printf ("cannot run: %s\n", yo_lasterr ());

    for (int i = 0; i < n; i++)
        good = good && a[i] == 3 * i + plus;

    yo_close (c);

    return good;
}

/* Two contexts share a file, which is written once.  */
static void
shared ()
{
    struct stat first, second;

    enter ();
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (!stat (file, &first));
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (!stat (file, &second));
    CHECK (first.st_ino == second.st_ino && first.st_size == second.st_size);

    /* A small difference makes another kernel.  */
    CHECK (works (2));
    CHECK (files () == 2);
    CHECK (works (1));
    leave ();
}

/* Equal kernels of one context are compiled once, whatever came before.  */
static void
again ()
{
    enter ();

    for (int i = 0; i < 3; i++)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, yo_f32, { 5 });

        store (x, -x);
        CHECK (!yo_compile (f));
    }

    CHECK (files () == 1);
    leave ();
}

/* Write SIZE bytes of P into the file if PUT is true, and read them from it
   otherwise.  */
static void
transfer (char *p, size_t size, bool put)
{
    FILE *stream = fopen (file, put ? "wb" : "rb");

    CHECK (stream
           && size
                  == (put ? fwrite (p, 1, size, stream)
                          : fread (p, 1, size, stream)));

    if (stream)
        fclose (stream);
}

/* A file with any damage is as good as none, and is replaced.  */
static void
damaged ()
{
    struct stat info;

    enter ();
    CHECK (works (1));
    CHECK (files () == 1 && !stat (file, &info));

    size_t size = info.st_size;
    char *p = allocate (size + 9), *q = allocate (size + 9);

    transfer (p, size, false);

    for (int i = 0; i < 24; i++)
    {
        size_t now = i < 4 ? size * i / 4 : i == 4 ? size + 9 : size;

        memcpy (q, p, size);

        if (i > 4 && i < 14)
            q[i * 3 - 15] ^= 0x10;

        if (i >= 14)
            q[rnd () % size] ^= 1;

        transfer (q, now, true);

        if (!CHECK (works (1)) || !CHECK (files () == 1)
            || !CHECK (!stat (file, &info) && info.st_size == off_t (size)))
            printf ("  damage %d\n", i);
    }

    leave ();
}

/* The files stay below 512 MiB.  */
static void
full ()
{
    char old[PATH_MAX];
    struct stat info;

    enter ();
    snprintf (old, sizeof old, "%s/llvmcache-old", home);

    FILE *stream = fopen (old, "wb");

    CHECK (stream && !fclose (stream) && !truncate (old, off_t (600) << 20));
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (stat (old, &info));
    CHECK (works (1));
    leave ();
}

/* YO_CACHE=0 writes no file.  */
static void
off ()
{
    enter ();
    setenv ("YO_CACHE", "0", 1);
    CHECK (works (1));
    CHECK (works (1));
    CHECK (files () == 0);
    leave ();
}

/* The cache is not necessary: the folder may be missing or closed.  */
static void
unusable ()
{
    enter ();
    setenv ("YO_HOME", "/dev/null/none", 1);
    CHECK (works (1));

    setenv ("YO_HOME", home, 1);

    /* No folder is closed for root.  */
    if (geteuid ())
    {
        CHECK (!chmod (home, 0500));
        CHECK (works (1));
    }

    /* What others can write is not safe to run.  */
    CHECK (!chmod (home, 0777));
    CHECK (works (1));
    CHECK (files () == 0);
    CHECK (!chmod (home, 0700));
    leave ();
}

/* Several processes fill the cache at once.  */
static void
parallel ()
{
    if (isgpu ())
    {
        skip ("processes that are copies of one with an open GPU");

        return;
    }

    enter ();

    for (int i = 0; i < 4; i++)
    {
        pid_t child = fork ();

        CHECK (child >= 0);

        if (!child)
            _exit (!works (1) || !works (2));
    }

    for (int i = 0; i < 4; i++)
    {
        int status;

        CHECK (wait (&status) > 0 && status == 0);
    }

    CHECK (files () == 2);
    leave ();
}

MAIN (TEST (shared), TEST (again), TEST (damaged), TEST (full), TEST (off),
      TEST (unusable), TEST (parallel))
