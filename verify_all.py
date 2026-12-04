"""One offline entry point for package, mathematics and disclosed arithmetic checks."""
from pathlib import Path
import hashlib
import json
import sys
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    manifest = json.loads((ROOT / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, digest in manifest['files_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    production = json.loads((ROOT / 'production_core_manifest.json').read_text(encoding='utf-8'))
    for name, digest in production['modules_sha256'].items():
        assert hashlib.sha256((ROOT / 'src' / name).read_bytes()).hexdigest() == digest, name
    # Match the original separate validation processes: HiGHS keeps a global
    # scheduler and cannot safely switch thread options between these suites.
    suites = []
    child = '''import sys,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path('src').resolve()))
suite=unittest.defaultTestLoader.discover('tests',pattern=sys.argv[1])
result=unittest.TextTestRunner(verbosity=1).run(suite)
print(json.dumps({'suite':sys.argv[1],'tests':result.testsRun,'passed':result.wasSuccessful()}))
sys.exit(0 if result.wasSuccessful() else 1)
'''
    for name in ['test_coverage_math.py','test_kde_weights.py','test_secondary_coverage_math.py','test_robustness.py']:
        process = subprocess.run([sys.executable,'-c',child,name],cwd=ROOT,capture_output=True,text=True)
        if process.returncode:
            print(process.stdout)
            print(process.stderr,file=sys.stderr)
            raise SystemExit(process.returncode)
        suites.append(json.loads(process.stdout.strip()))
    from verify_aggregates import verify
    from verify_robustness import verify as verify_robustness
    report = {'status':'passed', 'synthetic_tests':sum(s['tests'] for s in suites), 'isolated_suites':suites,
              'package_files_hash_checked':len(manifest['files_sha256']), 'aggregate_checks':verify(),
              'robustness_checks':verify_robustness(),
              'real_optimisation_rerun':False, 'raw_data_included':False}
    output = ROOT / 'local_outputs'
    output.mkdir(exist_ok=True)
    (output / 'verification.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
