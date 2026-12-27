# 씨트루 일체형 안테나 모듈 - Fusion 360 스크립트
# 실행 : 유틸리티 > 애드인 > 스크립트 및 애드인 > 내 스크립트 옆 + > 이 폴더 선택 > 실행
# 치수는 부품 확정 전의 출발값이다. 아래 값만 바꾸고 새 디자인에서 다시 실행하면 된다. 단위는 mm.
#
# 구조 : 접지판을 척추로 삼아 위에는 안테나만 · 아래에는 전자부품
#   R 레이돔 / A1 A2 이중 대역 안테나 / P 접지판 / M1 M2 수신 모듈 / C MCU·전원 보드 / B 하부 케이스 / T 마운트

import traceback

import adsk.core
import adsk.fusion

# ---------------- 치수 (mm) ----------------
LENGTH = 400.0          # 본체 길이
WIDTH = 90.0            # 본체 폭
HEIGHT = 55.0           # 본체 높이 (마운트 제외)
END_R = 35.0            # 양 끝 둥글림 반지름
WALL = 2.5              # 케이스 · 레이돔 벽 두께
ANT_SPACING = 300.0     # 안테나 중심 간격

PLATE_TOP = 25.0        # 접지판 윗면 높이 = 하부 케이스 높이
PLATE_T = 2.0           # 접지판 두께 (알루미늄)
PLATE_L, PLATE_W = 380.0, 80.0
PLATE_R = 30.0          # 접지판 모서리 둥글림 (둥근 케이스 안에 들어가도록)

ANT_SIZE = 35.0         # 이중 대역 안테나 한 변 (적층 패치 기준 가정값 · 실제 부품 치수로 교체)
ANT_T = 8.0             # 이중 대역 안테나 두께 (가정값)

BOARD_Z = 12.0          # 기판 아랫면 높이
BOARD_T = 1.6
RX_L, RX_W = 35.0, 25.0     # 수신 모듈 보드 (가정값)
MCU_L, MCU_W = 100.0, 60.0  # MCU · 전원 보드

POST_D = 6.0            # 접지판 받침 기둥 지름
POST_X, POST_Y = 110.0, 30.0
GASKET_T = 1.0          # 방수 패킹 두께

MOUNT_D = 40.0          # 마운트 지름
MOUNT_H = 30.0          # 마운트 돌출 길이 (나사 규격은 고른 마운트에 맞춤)
CABLE_HOLE_D = 16.0     # 케이블 인출 구멍 (마운트 중심)

RADOME_OPACITY = 0.35   # 레이돔 투명도 (안이 보이도록)

MM = 0.1  # Fusion 내부 단위는 cm
NEW = adsk.fusion.FeatureOperations.NewBodyFeatureOperation
JOIN = adsk.fusion.FeatureOperations.JoinFeatureOperation
CUT = adsk.fusion.FeatureOperations.CutFeatureOperation


def VI(mm):
    return adsk.core.ValueInput.createByReal(mm * MM)


def P(x, y):
    return adsk.core.Point3D.create(x * MM, y * MM, 0)


def new_comp(root, name):
    occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occ.component.name = name
    return occ.component


def extrude(comp, profile, z, h, op=NEW, body=None):
    ei = comp.features.extrudeFeatures.createInput(profile, op)
    ei.setDistanceExtent(False, VI(h))
    if z:
        ei.startExtent = adsk.fusion.OffsetStartDefinition.create(VI(z))
    if body is not None:
        ei.participantBodies = [body]
    return comp.features.extrudeFeatures.add(ei)


def box(root, name, cx, cy, l, w, z, h):
    comp = new_comp(root, name)
    sk = comp.sketches.add(comp.xYConstructionPlane)
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P(cx - l / 2, cy - w / 2), P(cx + l / 2, cy + w / 2))
    body = extrude(comp, sk.profiles.item(0), z, h).bodies.item(0)
    body.name = name
    return comp, body


def circle_profile(comp, cx, cy, d):
    sk = comp.sketches.add(comp.xYConstructionPlane)
    sk.sketchCurves.sketchCircles.addByCenterRadius(P(cx, cy), d / 2 * MM)
    return sk.profiles.item(0)


def round_corners(comp, body, r):
    """Fillet the four vertical edges of a box so it becomes a rounded bar."""
    edges = adsk.core.ObjectCollection.create()
    for e in body.edges:
        a, b = e.startVertex.geometry, e.endVertex.geometry
        if abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 1e-6 and abs(a.z - b.z) > 1e-6:
            edges.add(e)
    fillets = comp.features.filletFeatures
    fi = fillets.createInput()
    try:
        fi.edgeSetInputs.addConstantRadiusEdgeSet(edges, VI(r), False)
    except AttributeError:
        fi.addConstantRadiusEdgeSet(edges, VI(r), False)
    fillets.add(fi)


def hollow(comp, body, wall, top=False, bottom=False):
    """Shell the body, opening the top and/or bottom flat face."""
    faces = adsk.core.ObjectCollection.create()
    if top:
        faces.add(max(body.faces, key=lambda f: f.centroid.z))
    if bottom:
        faces.add(min(body.faces, key=lambda f: f.centroid.z))
    si = comp.features.shellFeatures.createInput(faces, False)
    si.insideThickness = VI(wall)
    comp.features.shellFeatures.add(si)


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox('디자인 작업공간에서 새 디자인을 연 뒤 실행하세요.')
            return
        root = design.rootComponent
        half = ANT_SPACING / 2

        # B + T : 하부 케이스 (위가 열린 통) + 한 몸 마운트 + 케이블 구멍
        case, case_body = box(root, 'B 하부 케이스 + T 마운트', 0, 0, LENGTH, WIDTH, 0, PLATE_TOP)
        round_corners(case, case_body, END_R)
        hollow(case, case_body, WALL, top=True)
        extrude(case, circle_profile(case, 0, 0, MOUNT_D), -MOUNT_H, MOUNT_H, JOIN, case_body)
        extrude(case, circle_profile(case, 0, 0, CABLE_HOLE_D), -MOUNT_H, MOUNT_H + WALL, CUT, case_body)

        # 받침 기둥 4개 : 케이스 바닥에서 접지판 아랫면까지
        posts = new_comp(root, '받침 기둥')
        sk = posts.sketches.add(posts.xYConstructionPlane)
        for sx in (-1, 1):
            for sy in (-1, 1):
                sk.sketchCurves.sketchCircles.addByCenterRadius(P(sx * POST_X, sy * POST_Y), POST_D / 2 * MM)
        profs = adsk.core.ObjectCollection.create()
        for i in range(sk.profiles.count):
            profs.add(sk.profiles.item(i))
        extrude(posts, profs, WALL, PLATE_TOP - PLATE_T - WALL)

        # M1 M2 : 수신 모듈 보드 (각 안테나 바로 밑) · C : MCU·전원 보드 (중앙)
        box(root, 'M1 수신 모듈', -half, 0, RX_L, RX_W, BOARD_Z, BOARD_T)
        box(root, 'M2 수신 모듈', half, 0, RX_L, RX_W, BOARD_Z, BOARD_T)
        box(root, 'C MCU · 전원 보드', 0, 0, MCU_L, MCU_W, BOARD_Z, BOARD_T)

        # P : 접지판 (위에는 안테나만)
        plate, plate_body = box(root, 'P 접지판', 0, 0, PLATE_L, PLATE_W, PLATE_TOP - PLATE_T, PLATE_T)
        round_corners(plate, plate_body, PLATE_R)

        # A1 A2 : 이중 대역 안테나 (같은 모델 · 같은 방향 · 같은 높이)
        box(root, 'A1 이중 대역 안테나', -half, 0, ANT_SIZE, ANT_SIZE, PLATE_TOP, ANT_T)
        box(root, 'A2 이중 대역 안테나', half, 0, ANT_SIZE, ANT_SIZE, PLATE_TOP, ANT_T)

        # 방수 패킹 : 케이스와 레이돔 사이 테두리
        gasket, gasket_body = box(root, '방수 패킹', 0, 0, LENGTH, WIDTH, PLATE_TOP, GASKET_T)
        round_corners(gasket, gasket_body, END_R)
        hollow(gasket, gasket_body, WALL, top=True, bottom=True)

        # R : 레이돔 (아래가 열린 덮개 · 반투명)
        radome_z = PLATE_TOP + GASKET_T
        radome, radome_body = box(root, 'R 레이돔', 0, 0, LENGTH, WIDTH, radome_z, HEIGHT - radome_z)
        round_corners(radome, radome_body, END_R)
        hollow(radome, radome_body, WALL, bottom=True)
        radome_body.opacity = RADOME_OPACITY

        gap = HEIGHT - WALL - (PLATE_TOP + ANT_T)
        app.activeViewport.fit()
        ui.messageBox('씨트루 안테나 모듈 생성 완료\n'
                      '안테나 중심 간격 : {:.0f} mm\n'
                      '안테나 윗면과 레이돔 사이 : {:.1f} mm'.format(ANT_SPACING, gap))
    except Exception:
        if ui:
            ui.messageBox('실패:\n{}'.format(traceback.format_exc()))
