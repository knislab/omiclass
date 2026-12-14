"""Explicit, hash-checked compatibility for the CLL execution-only repair.

Receipts and completed artifacts stay immutable. No arbitrary source/configuration
change is accepted: the complete old and repaired implementation maps are pinned.
"""
from .common import HOME, read


MANIFEST = HOME / 'compatibility' / 'cll_seed11_execution_v1.json'


def resolve(plan, current, sources):
    if not MANIFEST.is_file():
        return current, None
    manifest = read(MANIFEST)
    if str(plan['seed_root']) != manifest['seed_root']:
        return current, None
    if plan['identity'] != manifest['plan_identity']:
        raise ValueError('CLL resume configuration differs from the audited seed-11 plan; successful results were preserved')
    if current != manifest['repaired_implementation']:
        raise ValueError('CLL resume source differs from the audited execution-only repair; successful results were preserved')
    if sources != manifest['input_identities']:
        raise ValueError('CLL resume input identities changed; successful results were preserved')
    for lane in ('cpu', 'gpu'):
        original = read(HOME / 'cll/internal/results/seed_11' / (lane + '_provenance.json'))
        if (original['implementation'] != manifest['original_implementation'] or
                original['input_identities'] != manifest['input_identities']):
            raise ValueError('CLL original provenance differs from the audited compatibility manifest')
    return manifest['original_implementation'], str(MANIFEST)
