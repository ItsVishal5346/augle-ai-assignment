import io
from copy import deepcopy

from PIL import Image

from collect_and_annotate import save_candidate


class Response:
    status = 200

    def __init__(self, data):
        self.data = data

    def body(self):
        return self.data

    def text(self):
        return self.data.decode()

    def dispose(self):
        pass


class Client:
    def __init__(self, image):
        self.request = self
        self.image = image

    def get(self, url, timeout):
        return Response(self.image)


def test_collection_filters_and_attribution(tmp_path):
    image = Image.new("RGB", (640, 480), "red")
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG")
    context = Client(encoded.getvalue())
    info = dict(
        mime="image/jpeg",
        height=480,
        width=640,
        url="https://example.org/image.jpg",
        descriptionurl="https://example.org/File:photo",
        extmetadata={"LicenseShortName": {"value": "CC BY 4.0"}, "Artist": {"value": "<b>A</b>"}},
    )
    record = dict(imageinfo=[info], pageid=1, title="Fixture")
    settings = dict(delay=0.0, min_long=640, min_short=480, hash_distance=5, max_long=1600)
    args = record, "Fixture", context, settings, tmp_path
    accepted = save_candidate(*args, [])
    assert accepted["artist"] == "A" and accepted["width"] == 640
    assert (tmp_path / accepted["file_name"]).is_file()
    assert save_candidate(*args, [accepted]) is None
    other = deepcopy(record)
    other["imageinfo"][0]["width"] = 240
    assert save_candidate(other, *args[1:], []) is None
    info["extmetadata"]["LicenseShortName"]["value"] = "Unclear"
    assert save_candidate(*args, []) is None


def test_changed_flickr_license_skips_download(tmp_path):
    record = dict(
        provider="flickr",
        pageid=42,
        title="Arm",
        imageinfo=[
            dict(
                mime="image/jpeg",
                width=1024,
                height=768,
                descriptionurl="https://www.flickr.com/photos/example/42",
                url="https://example.org/42.jpg",
                extmetadata={
                    "LicenseShortName": {"value": "CC BY 2.0"},
                    "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/2.0/"},
                },
            )
        ],
    )
    context = Client(b'{"license":"https://creativecommons.org/licenses/by-nc/2.0/"}')
    assert (
        save_candidate(
            record, "robot", context, dict(delay=0, min_long=640, min_short=480), tmp_path, []
        )
        is None
    )
    assert not list(tmp_path.iterdir())
