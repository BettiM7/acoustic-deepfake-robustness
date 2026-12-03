#!/usr/bin/env python3
"""Lightweight PPTX package, notes, motion, and top-level geometry checks."""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
}
EMU = 914400


def check(path, expect_motion=False, require_notes=False):
    errors, warnings, slides = [], [], []
    report = {'file': str(path), 'errors': errors, 'warnings': warnings, 'slides': slides,
              'scope': 'Package/XML and top-level geometry only; not rendering, schema validation or playback.'}
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            errors.append(f'ZIP CRC failure: {bad}')
        members = z.namelist()
        if len(members) != len(set(members)):
            errors.append('Duplicate ZIP member names')
        roots = {}
        for name in members:
            if name.endswith(('.xml', '.rels')):
                try:
                    roots[name] = ET.fromstring(z.read(name))
                except ET.ParseError as e:
                    errors.append(f'{name}: malformed XML: {e}')
        pres = roots.get('ppt/presentation.xml')
        if pres is None:
            errors.append('Missing presentation XML')
            return report
        import posixpath
        def relations(part):
            directory, base = posixpath.split(part)
            root = roots.get(posixpath.join(directory, '_rels', base + '.rels'))
            return list(root) if root is not None else []
        def resolve(part, target):
            return target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(part), target))
        for name, root in roots.items():
            if not name.endswith('.rels'):
                continue
            directory, base = posixpath.split(name)
            part = posixpath.join(posixpath.dirname(directory), base[:-5])
            for rel in root:
                target = rel.get('Target', '')
                if rel.get('TargetMode') == 'External':
                    continue
                resolved = resolve(part, target.split('#')[0])
                if resolved not in members:
                    errors.append(f'{name}: missing relationship target {resolved}')
        size = pres.find('p:sldSz', NS)
        width = int(size.get('cx', '0')) if size is not None else 0
        height = int(size.get('cy', '0')) if size is not None else 0
        if not width or not height:
            errors.append('Missing/invalid slide dimensions')
        elif abs(width / height - 16 / 9) > 0.01:
            warnings.append('Slide dimensions are not 16:9')
        relmap = {r.get('Id'): resolve('ppt/presentation.xml', r.get('Target', '')) for r in relations('ppt/presentation.xml')}
        ordered = [relmap.get(s.get('{'+NS['r']+'}id')) for s in pres.findall('p:sldIdLst/p:sldId', NS)]
        if not ordered:
            errors.append('No referenced slides')
        total_targets = 0
        for index, part in enumerate(ordered, 1):
            root = roots.get(part)
            if root is None:
                errors.append(f'Slide {index}: missing XML {part}')
                continue
            prefix = f'Slide {index}'
            props = root.findall('.//p:cNvPr', NS)
            ids = [p.get('id') for p in props]
            names = {p.get('id'): p.get('name') for p in props}
            if len(ids) != len(set(ids)):
                errors.append(f'{prefix}: duplicate shape IDs')
            timing = root.find('p:timing', NS)
            targets, effects = [], []
            if timing is not None:
                targets = [t.get('spid') for t in timing.findall('.//p:spTgt', NS)]
                nodes = timing.findall('.//p:cTn', NS)
                tids = [n.get('id') for n in nodes]
                effects = [n.get('presetClass') for n in nodes if n.get('presetClass')]
                if None in tids or len(tids) != len(set(tids)):
                    errors.append(f'{prefix}: missing or duplicate timing IDs')
                for target in targets:
                    if target not in names:
                        errors.append(f'{prefix}: missing animation target {target}')
                if not targets:
                    warnings.append(f'{prefix}: timing tree has no shape targets')
            total_targets += len(targets)
            notes = []
            for rel in relations(part):
                if rel.get('Type', '').endswith('/notesSlide'):
                    nr = roots.get(resolve(part, rel.get('Target', '')))
                    if nr is not None:
                        for shape in nr.findall('.//p:sp', NS):
                            ph = shape.find('p:nvSpPr/p:nvPr/p:ph', NS)
                            if ph is not None and ph.get('type') == 'body':
                                notes.extend(t.text or '' for t in shape.findall('.//a:t', NS))
            has_notes = bool(''.join(notes).strip())
            if require_notes and not has_notes:
                errors.append(f'{prefix}: missing nonempty speaker notes body')
            rects = []
            tree = root.find('p:cSld/p:spTree', NS)
            if tree is not None:
                for shape in tree:
                    tag = shape.tag.split('}')[-1]
                    if tag not in ('sp', 'pic', 'graphicFrame', 'cxnSp', 'grpSp'):
                        continue
                    prop = shape.find('.//p:cNvPr', NS)
                    name = prop.get('name', '?') if prop is not None else '?'
                    xfrm = shape.find('p:spPr/a:xfrm', NS)
                    if xfrm is None:
                        xfrm = shape.find('p:xfrm', NS)
                    if xfrm is None:
                        xfrm = shape.find('p:grpSpPr/a:xfrm', NS)
                    if xfrm is None:
                        continue
                    if xfrm.get('rot', '0') != '0':
                        warnings.append(f'{prefix}: rotated shape {name}; inspect transformed bounds manually')
                    off, ext = xfrm.find('a:off', NS), xfrm.find('a:ext', NS)
                    if off is None or ext is None:
                        continue
                    x, y = int(off.get('x', '0')), int(off.get('y', '0'))
                    w, h = int(ext.get('cx', '0')), int(ext.get('cy', '0'))
                    tol = 0.03 * EMU
                    if min(w, h) < 0:
                        errors.append(f'{prefix}: negative shape extent {name}')
                    if width and height and (x < -tol or y < -tol or x+w > width+tol or y+h > height+tol):
                        warnings.append(f'{prefix}: possible out-of-slide shape {name}')
                    tx = shape.find('p:txBody', NS)
                    has_text = tx is not None and any((t.text or '').strip() for t in tx.findall('.//a:t', NS))
                    if has_text and w > 0 and h > 0:
                        rects.append((name, x, y, w, h))
            for i, (a, x, y, w, h) in enumerate(rects):
                for b, xx, yy, ww, hh in rects[i+1:]:
                    overlap = max(0, min(x+w, xx+ww)-max(x, xx))*max(0, min(y+h, yy+hh)-max(y, yy))
                    if overlap/min(w*h, ww*hh) > 0.10:
                        warnings.append(f'{prefix}: overlapping text-box bounds {a!r} / {b!r}; inspect visually')
            slides.append({'slide': index, 'part': part, 'notes': has_notes,
                           'animation_targets': [{'id': t, 'name': names.get(t)} for t in targets],
                           'preset_classes': effects, 'transition': root.find('p:transition', NS) is not None})
        report['slide_count'] = len(slides)
        report['animation_target_references'] = total_targets
        if expect_motion and not total_targets:
            errors.append('Expected native object animation targets; none found (transitions alone do not qualify)')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pptx', type=Path)
    parser.add_argument('--expect-motion', action='store_true')
    parser.add_argument('--require-notes', action='store_true')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    try:
        report = check(args.pptx, args.expect_motion, args.require_notes)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as e:
        report = {'file': str(args.pptx), 'errors': [str(e)], 'warnings': []}
    out = json.dumps(report, indent=2, ensure_ascii=False)
    print(out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out + '\n', encoding='utf-8')
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    sys.exit(main())
