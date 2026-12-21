import arche


def test_python_import_and_version() -> None:
    ver = arche.version()
    assert isinstance(ver, str)
    assert ver == "0.1.0"
    assert arche.__version__ == ver
