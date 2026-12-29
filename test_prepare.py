import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from prepare import labels, prepare

BOX = """<object><name>UAV</name><bndbox>
<xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax>
</bndbox></object>"""
XML = f"<annotation><size><width>100</width><height>50</height></size>{BOX}</annotation>"


class ConversionTests(unittest.TestCase):
    def test_coordinates(self):
        self.assertEqual(list(map(float, labels(XML).split())), [0, .3, .4, .4, .4])

    def test_multiple(self):
        self.assertEqual(labels(XML.replace(BOX, BOX * 2)), labels(XML) * 2)

    def test_invalid(self):
        for bad in ("nan", "102", "9"):
            with self.assertRaises(ValueError):
                labels(XML.replace(">50</xmax>", f">{bad}</xmax>"))

    def test_one_pixel_overflow(self):
        edge = XML.replace("50</xmax>", "100</xmax>").replace("30</ymax>", "50</ymax>")
        overflow = edge.replace("100</xmax>", "101</xmax>").replace("50</ymax>", "51</ymax>")
        self.assertEqual(labels(overflow), labels(edge))

    def test_zero_area_keeps_other_objects(self):
        flat = BOX.replace("30</ymax>", "10</ymax>")
        with self.assertWarnsRegex(UserWarning, "zero-area"):
            self.assertEqual(labels(XML.replace(BOX, flat + BOX)), labels(XML))
        with self.assertWarns(UserWarning), self.assertRaises(ValueError):
            labels(XML.replace(BOX, flat))

    def test_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            out = raw / "out"
            for split in ("train", "val", "test"):
                with ZipFile(raw / f"{split}.zip", "w") as archive:
                    archive.writestr(f"{split}/img/00001.jpg", split.encode())
                    archive.writestr(f"{split}/xml/00001.xml", XML)
            prepare(raw, out)
            for split in ("train", "val", "test"):
                self.assertEqual((out / f"images/{split}/00000.jpg").read_bytes(), split.encode())
                self.assertEqual((out / f"labels/{split}/00000.txt").read_text(), labels(XML))
                self.assertIn(f"{split}: images/{split}", (out / "data.yaml").read_text())
            with self.assertRaises(FileExistsError):
                prepare(raw, out)

    def test_missing_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            with ZipFile(raw / "train.zip", "w") as archive:
                archive.writestr("img/1.jpg", b"fixture")
            with self.assertRaises(ValueError):
                prepare(raw, raw / "out")
            self.assertFalse((raw / "out").exists())
