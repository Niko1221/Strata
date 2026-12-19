# PyInstaller recipe for the RigBench desktop app:  pyinstaller tools/rigbench/packaging/rigbench.spec
# macOS: dist/RigBench.app   Windows: dist/RigBench/RigBench.exe
import os
import sys

HERE = SPECPATH  # noqa: F821 - set by PyInstaller
ROOT = os.path.dirname(HERE)
ICON = os.path.join(HERE, "icon.png")

a = Analysis(  # noqa: F821
    [os.path.join(ROOT, "rigbench_app.py")],
    pathex=[ROOT],
    datas=[(os.path.join(ROOT, "rigbench", "web"), os.path.join("rigbench", "web"))],
    hiddenimports=["keyring.backends.macOS", "keyring.backends.Windows"],
    excludes=["tkinter"],
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RigBench", console=False, icon=ICON)  # noqa: F821
coll = COLLECT(exe, a.binaries, a.datas, name="RigBench")  # noqa: F821
if sys.platform == "darwin":
    app = BUNDLE(coll, name="RigBench.app", icon=ICON, bundle_identifier="org.rigbench.app",  # noqa: F821
                 info_plist={"CFBundleShortVersionString": "0.2.0", "NSHighResolutionCapable": True,
                             "LSMinimumSystemVersion": "12.0"})
