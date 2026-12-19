from desk_harness.perception.pixel_space import (
    displayed_size,
    front_only_images,
    map_model_pixels,
    pixels_for_model,
)


def test_displayed_size_downscales_long_edge():
    assert displayed_size(640, 360, 512) == (512, 288)
    assert displayed_size(320, 240, 512) == (320, 240)


def test_map_model_pixels_scales_hint_and_box():
    mapped = map_model_pixels(
        {"query": "手表", "pixel_hint": [256, 144], "box_hint_xywh": [100, 50, 32, 16]},
        sent_wh=(512, 288),
        native_wh=(640, 360),
    )
    assert mapped["pixel_hint"] == [320.0, 180.0]
    assert mapped["box_hint_xywh"] == [125.0, 62.5, 40.0, 20.0]
    assert mapped["query"] == "手表"


def test_map_is_identity_when_sizes_match():
    args = {"pixel_hint": [10, 20]}
    assert map_model_pixels(args, sent_wh=(640, 360), native_wh=(640, 360))["pixel_hint"] == [10, 20]


def test_result_pixels_match_the_attached_image():
    shown = pixels_for_model(
        {"center_uv": [320.0, 180.0], "box_xywh": [300.0, 160.0, 40.0, 20.0], "image_wh": [640, 360]},
        native_wh=(640, 360),
        sent_wh=(512, 288),
    )
    assert shown["center_uv"] == [256.0, 144.0]
    assert shown["box_xywh"] == [240.0, 128.0, 32.0, 16.0]
    assert shown["image_wh"] == [512, 288]
    assert shown["pixel_frame"] == "attached_front"


def test_front_only_drops_wrist():
    images = front_only_images({"wrist": "w", "front": "f"})
    assert images == {"front": "f"}
    assert front_only_images({"wrist": "w"}) is None
