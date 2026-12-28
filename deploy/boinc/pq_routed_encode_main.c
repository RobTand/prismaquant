#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PQ_PYTHON_BIN
#define PQ_PYTHON_BIN "/opt/prismaquant/bin/python3"
#endif
#ifndef PQ_WORKER_MODULE
#define PQ_WORKER_MODULE "prismaquant.pq_worker_daemon_v2"
#endif
#define OFFER "offer_bundle.json"

static int allowed(const char *name) {
    static const char *const names[] = {
        ".", "..", OFFER, "init_data.xml", "boinc_lockfile", "stderr.txt",
        "boinc_finish_called", "boinc_temporary_exit", "result.json", "pq_routed_encode", NULL
    };
    for (size_t i = 0; names[i]; ++i)
        if (strcmp(name, names[i]) == 0)
            return 1;
    return 0;
}

int main(void) {
    DIR *slot = opendir(".");
    if (!slot)
        return 1;
    errno = 0;
    struct dirent *entry;
    while ((entry = readdir(slot)))
        if (!allowed(entry->d_name))
            return 1;
    if (errno || closedir(slot))
        return 1;

    int fd = open(OFFER, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || (st.st_mode & 0111)
        || st.st_size <= 0 || st.st_size > (1 << 20) || close(fd))
        return 1;

    char *const fixed_argv[] = {
        PQ_PYTHON_BIN, "-I", "-m", PQ_WORKER_MODULE, "--boinc-offer", OFFER, NULL
    };
    char *const clean_env[] = {
        "PATH=/usr/bin:/bin", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1",
        "PYTHONDONTWRITEBYTECODE=1", "HOME=/nonexistent", "LC_ALL=C", NULL
    };
    execve(PQ_PYTHON_BIN, fixed_argv, clean_env);
    return 1;
}
