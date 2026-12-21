"""Which recycling bin each waste class belongs in, using Malaysia's common blue / brown / orange scheme."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Bin:
    key: str        # CSS class: sets the panel colour and the shape of the slot
    name: str
    tip: str


BLUE_TIP = "Keep it clean and dry. Food-stained or greasy pieces go in general waste."
BINS = {
    "cardboard": Bin("blue", "Blue bin", f"Flatten it first. {BLUE_TIP}"),
    "paper": Bin("blue", "Blue bin", BLUE_TIP),
    "glass": Bin("brown", "Brown bin", "Empty and rinse it. Broken glass, mirrors and ceramics don't belong here."),
    "metal": Bin("orange", "Orange bin", "Empty and rinse it. Crush cans to save space."),
    "plastic": Bin("orange", "Orange bin", "Empty and rinse it, then squash bottles flat."),
    "trash": Bin("general", "General waste", "This can't be recycled. Keep it out of the coloured bins."),
}
DISPLAY_NAMES = {name: name.capitalize() for name in BINS} | {"trash": "Non-recyclable"}
