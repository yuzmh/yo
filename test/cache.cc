/* cache.cc - The files of compiled kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>

/* The folder of a test, and the only file in it.  */
static char Home[64], File[PATH_MAX];

/* Use a new folder for the cache.  */
static void
enter ()
{
    strcpy (Home, "/tmp/yo-cache.XXXXXX");

    if (!mkdtemp (Home))
    {
        perror ("mkdtemp");
        exit (1);
    }

    setenv ("YO_HOME", Home, 1);
    unsetenv ("YO_CACHE");
}

/* Return the number of files in the folder, and note the name of the last.  */
static int
files ()
{
    DIR *Dir = opendir (Home);
    struct dirent *Item;
    int Count = 0;

    while (Dir && (Item = readdir (Dir)))
    {
        if (strncmp (Item->d_name, "llvmcache-", 10))
            continue;

        snprintf (File, sizeof File, "%s/%s", Home, Item->d_name);
        Count++;
    }

    if (Dir)
        closedir (Dir);

    return Count;
}

/* Remove the folder.  */
static void
leave ()
{
    while (files ())
        unlink (File);

    snprintf (File, sizeof File, "%s/llvmcache.timestamp", Home);
    unlink (File);
    CHECK (!rmdir (Home));
}

/* Compute 3 x + PLUS in a new context.  Return whether it is right.  */
static bool
works (int32_t Plus)
{
    enum
    {
        SizeN = 9
    };

    std::unique_ptr<ctx> C = ctx::open (Device);
    fn K = C->kernel ();
    val X = K.arg (yo_i32, { SizeN });

    buf B = C->bufnew (yo_i32, { SizeN });

    int32_t A[SizeN];
    bool Good;

    for (int I = 0; I < SizeN; I++)
        A[I] = I;

    store (X, add (mul (X, X.num (3)), X.num (Plus)));

    Good = B && B.write (A) && K.launch ({ B }) && B.read (A);

    if (!Good)
        printf ("cannot run: %s\n", yo_error ());

    for (int I = 0; I < SizeN; I++)
        Good = Good && A[I] == 3 * I + Plus;

    return Good;
}

/* Two contexts share a file, which is written once.  */
static void
shared ()
{
    struct stat First, Second;

    enter ();
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (!stat (File, &First));
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (!stat (File, &Second));
    CHECK (First.st_ino == Second.st_ino && First.st_size == Second.st_size);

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

    for (int I = 0; I < 3; I++)
    {
        fn K = Ctx->kernel ();
        val X = K.arg (yo_f32, { 5 });

        store (X, neg (X));
        CHECK (K.compile ());
    }

    CHECK (files () == 1);
    leave ();
}

/* Read the file into P, or write it from there.  */
static void
transfer (char *P, size_t Size, bool IsWrite)
{
    FILE *F = fopen (File, IsWrite ? "wb" : "rb");

    CHECK (
        F
        && Size == (IsWrite ? fwrite (P, 1, Size, F) : fread (P, 1, Size, F)));

    if (F)
        fclose (F);
}

/* A file with any damage is as good as none, and is replaced.  */
static void
damaged ()
{
    struct stat Info;
    size_t Size;
    char *P, *Q;

    enter ();
    CHECK (works (1));
    CHECK (files () == 1 && !stat (File, &Info));
    Size = (size_t)Info.st_size;
    P = allocate (Size + 9);
    Q = allocate (Size + 9);
    transfer (P, Size, false);

    for (int I = 0; I < 24; I++)
    {
        size_t Now = I < 4 ? Size * (size_t)I / 4 : I == 4 ? Size + 9 : Size;

        memcpy (Q, P, Size);

        if (I > 4 && I < 14)
            Q[I * 3 - 15] ^= 0x10;

        if (I >= 14)
            Q[getRandom () % Size] ^= 1;

        transfer (Q, Now, true);

        if (!CHECK (works (1)) || !CHECK (files () == 1)
            || !CHECK (!stat (File, &Info) && (size_t)Info.st_size == Size))
            printf ("  damage %d\n", I);
    }

    leave ();
}

/* The files stay below 512 MiB.  */
static void
full ()
{
    char Old[PATH_MAX];
    struct stat Info;

    enter ();
    snprintf (Old, sizeof Old, "%s/llvmcache-old", Home);
    FILE *F = fopen (Old, "wb");
    CHECK (F && !fclose (F) && !truncate (Old, off_t (600) << 20));
    CHECK (works (1));
    CHECK (files () == 1);
    CHECK (stat (Old, &Info));
    CHECK (works (1));
    leave ();
}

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

    setenv ("YO_HOME", Home, 1);
    CHECK (!chmod (Home, 0500));
    CHECK (works (1));

    /* What others can write is not safe to run.  */
    CHECK (!chmod (Home, 0777));
    CHECK (works (1));
    CHECK (files () == 0);
    CHECK (!chmod (Home, 0700));
    leave ();
}

/* Several processes fill the cache at once.  */
static void
parallel ()
{
    if (isGPU ())
    {
        skip ("processes that are copies of one with an open GPU");

        return;
    }

    enter ();

    for (int I = 0; I < 4; I++)
    {
        pid_t Child = fork ();

        CHECK (Child >= 0);

        if (!Child)
            _exit (!works (1) || !works (2));
    }

    for (int I = 0; I < 4; I++)
    {
        int Status;

        CHECK (wait (&Status) > 0 && Status == 0);
    }

    CHECK (files () == 2);
    leave ();
}

MAIN (TEST (shared), TEST (again), TEST (damaged), TEST (full), TEST (off),
      TEST (unusable), TEST (parallel))
