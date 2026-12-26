"""Atomic sibling-directory staging and publication for PQX checkpoints."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .io_buffers import rename_new_at
from .pqx_checkpoint import fsync_dir


@contextmanager
def staged_checkpoint(dst):
    """Publish a complete sibling directory in one rename. Check the destination first if rename flags fail."""
    with TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}.") as tmp:
        stage = Path(tmp)
        yield stage
        stage.chmod(0o755)
        fsync_dir(stage)
        parent = os.open(dst.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                rename_new_at(parent, stage.name, dst.name)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                if os.path.lexists(dst):
                    raise FileExistsError(dst) from error
                os.rename(stage, dst)
            os.fsync(parent)
        finally:
            os.close(parent)
