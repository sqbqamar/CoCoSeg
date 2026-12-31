"""Copy downloaded release files of the trained networks to CoCoSeg/checkpoints/, after checking them.

    python CoCoSeg/scripts/place_weights.py <folder with the downloaded files>
"""
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {
    'camus_fold0.pt': ('CoCoSeg/checkpoints/camus/fold0.pt', 'd943d5a0d71d40bfcde4d7f82a4a0ec2c54b5ae77baca75cfda42991b7d3f7aa'),
    'camus_fold1.pt': ('CoCoSeg/checkpoints/camus/fold1.pt', '2ecfc15bec6cc3e24184c312b598b5e137dca1cce75183f4f8f3301e695d9921'),
    'camus_fold2.pt': ('CoCoSeg/checkpoints/camus/fold2.pt', '856b35a4894b373ba249c0a877648db3358857be3233b7ba2e2806a92640c604'),
    'camus_fold3.pt': ('CoCoSeg/checkpoints/camus/fold3.pt', 'f213a77674657d499c503e0242a6c7b8f02be68fb4c898e32cde1fdf7fbfb291'),
    'camus_fold4.pt': ('CoCoSeg/checkpoints/camus/fold4.pt', '140568f7857a4d4b7471bf5e845223e08856f4ca214d3cca5a0d1493e3718d66'),
    'camus_single.pt': ('CoCoSeg/checkpoints/camus/single.pt', '7118ed2f86a08b9043a13d7155203d3a93d509fc2bb976d6c246e6a95e85ad15'),
    'camus_official_single.pt': ('CoCoSeg/checkpoints/camus_official/single.pt', '95de46b7663f739d53321296ad4e8587b4728d88de2ed1ad3ba50a0d3067f91a'),
    'isic_fold0.pt': ('CoCoSeg/checkpoints/isic/fold0.pt', '23fa3c506017f7960f9b865acec0672c86a97dad66a43cd8564d11e820bb0692'),
    'isic_fold1.pt': ('CoCoSeg/checkpoints/isic/fold1.pt', '259e5da69d9ce411294c54235ff37d54790c04d22a4334097d96f1f1ddaf1813'),
    'isic_fold2.pt': ('CoCoSeg/checkpoints/isic/fold2.pt', '363f7d1f82602d32b7d8b43239b9e10ee6f23dffacd55165d558f130127662ac'),
    'isic_single.pt': ('CoCoSeg/checkpoints/isic/single.pt', 'c955cf37bcccfaf5b61f08683b92614382d896a6298c513505f7057d5d8b1529'),
    'polyp_fold0.pt': ('CoCoSeg/checkpoints/polyp/fold0.pt', '4c74d663782b476f19019da26139f774f9e6debcffc77b7ccd51e687f1866ecb'),
    'polyp_fold1.pt': ('CoCoSeg/checkpoints/polyp/fold1.pt', 'd2a8f859ebd974a93565e6abc5b1f6f041ab59c2e26b31ee70373615e4001810'),
    'polyp_fold2.pt': ('CoCoSeg/checkpoints/polyp/fold2.pt', 'c86ddf9bea6d36fdce1c93897547fbe0748d498f2e8252782fc3d0e119124600'),
    'polyp_fold3.pt': ('CoCoSeg/checkpoints/polyp/fold3.pt', '38f057243e25d4712ed15f196174e251d388c631b2bdd2a9d682850340e49179'),
    'polyp_fold4.pt': ('CoCoSeg/checkpoints/polyp/fold4.pt', '2f682832eade16bc5b39a1bebbbfba444d29ac07bbf0f34326fd7a34dfddc662'),
    'polyp_single.pt': ('CoCoSeg/checkpoints/polyp/single.pt', '70b660b6b72bd3c1b4b80363135cece1dc57a3ecc0471c0c9891e908bc418086'),
    'refuge_fold0.pt': ('CoCoSeg/checkpoints/refuge/fold0.pt', 'bce4ffb86fc29e585d182a4a7bc795061ec09899422a6dcf94fc43f3f616d7fa'),
    'refuge_fold1.pt': ('CoCoSeg/checkpoints/refuge/fold1.pt', 'b151e24ff9f9dd9f05137879cf06f2099eb3338b2eb3bca1faf9e237a74067b3'),
    'refuge_fold2.pt': ('CoCoSeg/checkpoints/refuge/fold2.pt', '4ec0b80522c5efaf4a52492b4287682063a32cc2878377660c8a0a1b43e30f2a'),
    'refuge_fold3.pt': ('CoCoSeg/checkpoints/refuge/fold3.pt', '807a455b8d73c5aa0905ca797d95b0ea09e757b5e3750f6e00f416d7a08cd5c5'),
    'refuge_fold4.pt': ('CoCoSeg/checkpoints/refuge/fold4.pt', '25f92e33509591be96ed505d45af0e0f41c5caaab2a5a9d27baf425ba52ee6ba'),
    'refuge_localiser.pt': ('CoCoSeg/checkpoints/refuge/localiser.pt', '316558218d89176f000221895af4933b6124f3454273be416e5714ad7cc15f1e'),
    'refuge_single.pt': ('CoCoSeg/checkpoints/refuge/single.pt', '01aa89c1f3d5e4549a56b5386b0e6242d869b36e369ff0409816384b5a64d0c3'),
    'refuge_official_single.pt': ('CoCoSeg/checkpoints/refuge_official/single.pt', '9f3a4dc19df1d6104a350db1fb18065880e583450e5f9dfb46ab0e0e930e9a31'),
}


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


src = Path(sys.argv[1])
done = 0
for name, (rel, digest) in EXPECTED.items():
    f = src / name
    if not f.exists():
        print("missing:", name)
        continue
    if sha256(f) != digest:
        print("checksum differs, skipped:", name)
        continue
    dst = ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, dst)
    done += 1
print(f"{done} of {len(EXPECTED)} networks placed")
