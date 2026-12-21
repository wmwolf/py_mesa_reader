import os

import numpy as np
import pytest

import mesa_reader as mr

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
HISTORY = os.path.join(DATA_DIR, "LOGS", "history.data")
RESTART_HISTORY = os.path.join(DATA_DIR, "restart_history.data")
PROFILE = os.path.join(DATA_DIR, "LOGS", "profile1.data")


def test_reads_bulk_data():
    m = mr.MesaData(HISTORY)
    assert m.is_history()
    assert "model_number" in m.bulk_names
    assert isinstance(m.bulk_names, tuple)
    np.testing.assert_array_equal(m.model_number, [5, 10, 15, 20])
    np.testing.assert_allclose(m.star_age, [500.0, 1000.0, 1500.0, 2000.0])


def test_header_values_are_typed():
    # The header row must be parsed into native Python values, not left as raw
    # strings (regression guard for the pandas backend dropping eval()).
    m = mr.MesaData(HISTORY)
    assert m.initial_mass == 1.0
    assert isinstance(m.initial_mass, float)
    assert m.initial_z == 0.02
    assert m.version_number == "24.08.1"


def test_attribute_access_matches_data_method():
    m = mr.MesaData(HISTORY)
    np.testing.assert_array_equal(m.star_age, m.data("star_age"))
    assert m.initial_mass == m.header("initial_mass")


def test_log_linear_inference():
    m = mr.MesaData(PROFILE)
    # logRho is present; requesting Rho should exponentiate it.
    np.testing.assert_allclose(m.data("Rho"), 10 ** m.data("logRho"))
    # L is present; requesting log_L should take its log10.
    np.testing.assert_allclose(m.data("log_L"), np.log10(m.data("L")))


def test_invalid_key_raises():
    m = mr.MesaData(HISTORY)
    with pytest.raises(KeyError):
        m.data("not_a_real_column")


def test_remove_backups_restores_monotonic_model_numbers():
    # The file contains a run to model 21 followed by a restart from model 10
    # (1..21, then 10, 15, 20, 25). After scrubbing, model_number must be the
    # surviving monotonic sequence with all superseded rows obliterated.
    m = mr.MesaData(RESTART_HISTORY)
    expected = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25]
    np.testing.assert_array_equal(m.model_number, expected)
    assert np.all(np.diff(m.model_number) > 0)
    # Bulk columns must stay row-aligned with the kept model numbers.
    np.testing.assert_allclose(m.star_age, np.array(expected) * 100.0)


def test_remove_backups_noop_on_clean_history():
    m = mr.MesaData(HISTORY)
    before = m.model_number.copy()
    m.remove_backups()
    np.testing.assert_array_equal(m.model_number, before)


def test_data_at_model_number():
    m = mr.MesaData(HISTORY)
    assert m.data_at_model_number("star_age", 15) == 1500.0
    assert m.index_of_model_number(15) == 2


def test_profile_is_not_history():
    p = mr.MesaData(PROFILE)
    assert not p.is_history()
    assert p.model_number == 10  # from the header, not bulk data


def test_unknown_file_type_raises(tmp_path):
    bogus = tmp_path / "data.unknown"
    bogus.write_text("nothing useful\n")
    with pytest.raises(mr.UnknownFileTypeError):
        mr.MesaData(str(bogus))


def _write_history(path, initial_mass):
    def row(*cols):
        return "".join(f" {c:>27}" for c in cols)

    lines = [
        row(1, 2, 3),
        row("version_number", "initial_mass", "initial_z"),
        row('"r24.03.1"', initial_mass, "2.0000000000000000E-02"),
        "",
        row(1, 2, 3),
        row("model_number", "star_age", "log_L"),
        row(1, "1.0000000000000000E-05", "0.1234"),
        row(2, "2.2000000000000000E-05", "0.1240"),
    ]
    path.write_text("\n".join(lines) + "\n")


def _write_model(path, dq_value):
    path.write_text(
        "     4 -- test model for mesa/star.\n"
        " \n"
        "     M/Msun      1.0000000000000000D+00\n"
        "     net_name   'basic.net'\n"
        " \n"
        "        lnd                        dq\n"
        f"    1    -1.7225244447562943D+01     {dq_value}\n"
        "    2    -1.7166977301045829E+01     2.2159624778686593E-09\n"
        " \n"
    )


def test_header_expressions_are_not_executed(tmp_path):
    # Header values must be parsed as literals, never evaluated as code (#27).
    marker = tmp_path / "pwned"
    history = tmp_path / "history.data"
    _write_history(history, f"__import__('pathlib').Path({str(marker)!r}).touch()")
    with pytest.raises(ValueError):
        mr.MesaData(str(history))
    assert not marker.exists()


def test_model_expressions_are_not_executed(tmp_path):
    marker = tmp_path / "pwned"
    model = tmp_path / "bad.mod"
    _write_model(model, f"__import__('pathlib').Path({str(marker)!r}).touch()")
    with pytest.raises(ValueError):
        mr.MesaData(str(model))
    assert not marker.exists()


def test_model_reads_fortran_numbers(tmp_path):
    # Fortran drops the exponent letter when a three-digit exponent does not
    # fit the field, e.g. 9.9999999999999982-100 for ~1e-99.
    model = tmp_path / "ok.mod"
    _write_model(model, "9.9999999999999982-100")
    m = mr.MesaData(str(model))
    assert m.header("M/Msun") == 1.0
    assert m.header("net_name") == "basic.net"
    np.testing.assert_allclose(m.lnd, [-17.225244447562943, -17.166977301045829])
    np.testing.assert_allclose(m.dq, [9.9999999999999982e-100, 2.2159624778686593e-09])
