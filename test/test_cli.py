from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from autodistill import cli


@pytest.mark.parametrize("extension", [None, "png", ".png"])
def test_directory_labeling_forwards_only_the_requested_extension(
    extension, monkeypatch, tmp_path
):
    images = tmp_path / "images"
    images.mkdir()
    output = tmp_path / "dataset"
    base_model = Mock()
    load_model = Mock(side_effect=[Mock(return_value=base_model), Mock()])
    monkeypatch.setattr(cli, "import_requisite_module", load_model)

    options = [
        str(images),
        "--ontology",
        '{"object": "label"}',
        "--output",
        str(output),
    ]
    if extension is not None:
        options.extend(["--extension", extension])
    result = CliRunner().invoke(cli.main, options)

    assert result.exit_code == 0, result.output
    expected = {"extension": ".png"} if extension is not None else {}
    base_model.label.assert_called_once_with(
        input_folder=str(images), output_folder=str(output), **expected
    )
