"""The Stage 1 format alias of a Stage 1b fold: ``<format>#kl_kfac_<sigma>``. A leaf with no PrismaQuant import.

``#`` is no format-name character; Tessera names already use ``@``."""
SEP = "#"


def fold_alias(fmt, sigma):
    return f"{fmt}{SEP}kl_kfac_{sigma}"


def base_format(fmt):
    return fmt.partition(SEP)[0]


def is_fold(fmt):
    return SEP in fmt
