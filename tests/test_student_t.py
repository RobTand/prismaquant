import math

import pytest

from prismaquant.student_t import student_t_upper_tail
from tools import full_kl_teacher_payload as teacher


@pytest.mark.parametrize(("statistic", "df", "reason"), [
    (0.0, 0.0, "degrees of freedom"), (0.0, math.inf, "degrees of freedom"),
    (math.nan, 7.0, "statistic"),
])
def test_teacher_payload_retains_its_error_type(statistic, df, reason):
    with pytest.raises(teacher.TeacherPayloadError, match=reason):
        teacher.student_t_upper_tail(statistic, df)


@pytest.mark.parametrize(
    ("statistic", "degrees_of_freedom"),
    [
        (0.0, 7.0), (1.0, 7.0), (3.9, 7.0), (7.88, 7.0), (-2.5, 7.0),
        (0.5, 1.0), (2.0, 2.5), (4.3, 35.0), (12.0, 1023.0), (24.0, 4000.0),
    ],
)
def test_student_t_upper_tail_matches_scipy(statistic, degrees_of_freedom):
    scipy_stats = pytest.importorskip("scipy.stats")
    expected = float(scipy_stats.t.sf(statistic, degrees_of_freedom))
    observed = student_t_upper_tail(statistic, degrees_of_freedom)
    assert observed == pytest.approx(expected, rel=1e-9, abs=1e-300)
