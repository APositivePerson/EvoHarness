"""Parameterized static collision geometry, with a matching line-of-sight boundary."""

from functools import lru_cache
from hashlib import sha256
import xml.etree.ElementTree as ET
import mujoco as mj
from evo.doctor import XML


@lru_cache(maxsize=80)
def geometry(sign, edge, depth):
    if not (2.8 <= edge <= 3.68 and 0.67 <= depth <= 1.45):
        raise ValueError("corner out of bounds")
    tree = ET.parse(XML if sign == 1 else XML.with_name("right.xml"))
    g = tree.find('worldbody/geom[@name="corner"]')
    west = -1.4 if sign == 1 else -2.8
    g.set("pos", f"{(west + edge) / 2} {sign * (4.2 + depth) / 2} .75")
    g.set("size", f"{(edge - west) / 2} {(4.2 - depth) / 2} .75")
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    return mj.MjModel.from_xml_string(xml), sha256(xml.encode()).hexdigest()
