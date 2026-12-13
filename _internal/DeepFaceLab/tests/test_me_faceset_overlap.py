"""Compare loose and archived raw DFL images without changing the sampler."""
import shutil

import pytest

from me_backend.data import AlignedDataset, require_distinct_facesets
from tests.me_fixtures import make_aligned
from tests.test_me_data_features import pack_fixture, small


@pytest.mark.parametrize('src_kind', ['loose', 'pak', 'zip'])
@pytest.mark.parametrize('dst_kind', ['loose', 'pak', 'zip'])
@pytest.mark.parametrize('overlap', [False, True])
def test_identity_data_content_check(tmp_path, src_kind, dst_kind, overlap):
    src = make_aligned(tmp_path / 'src', count=3)
    dst = make_aligned(tmp_path / 'dst', count=4, offset=29)
    if overlap:
        subdir = dst / 'person'
        subdir.mkdir()
        shutil.copyfile(src / '002.jpg', subdir / 'renamed.jpg')
    if src_kind != 'loose':
        src = pack_fixture(src, src_kind)
    if dst_kind != 'loose':
        dst = pack_fixture(dst, dst_kind)
    with AlignedDataset(src, small(), True, 1) as a, AlignedDataset(dst, small(), False, 2) as b:
        if overlap:
            with pytest.raises(ValueError, match='share aligned'):
                require_distinct_facesets(a, b)
        else:
            require_distinct_facesets(a, b)
