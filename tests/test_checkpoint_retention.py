from src.checkpoint_retention import retain_checkpoints


def create(root,step,parts=('model','optim')):
    for part in parts:(root/f'iter{step:06d}_{part}.pt').write_bytes(b'checkpoint')


def test_incomplete_save_does_not_delete_recoverable_checkpoint(tmp_path):
    create(tmp_path,1000);create(tmp_path,2000,('model',))
    assert retain_checkpoints(tmp_path,2000)==[]
    assert (tmp_path/'iter001000_optim.pt').exists()
    create(tmp_path,2000,('optim',))
    deleted=retain_checkpoints(tmp_path,2000)
    assert len(deleted)==2 and sorted(p.name for p in tmp_path.iterdir())==['iter002000_model.pt','iter002000_optim.pt']


def test_retention_removes_old_orphans_and_preserves_unrelated_files(tmp_path):
    create(tmp_path,0,('model',));create(tmp_path,1000);create(tmp_path,2000);create(tmp_path,3000)
    (tmp_path/'notes.pt').write_text('retain');create(tmp_path,4000,('model',))
    retain_checkpoints(tmp_path,3000,2)
    assert not (tmp_path/'iter000000_model.pt').exists()
    assert not (tmp_path/'iter001000_model.pt').exists()
    assert (tmp_path/'iter002000_model.pt').exists() and (tmp_path/'notes.pt').exists()
    assert (tmp_path/'iter004000_model.pt').exists()


def test_ba_sidecar_is_required_before_replacing_previous_state(tmp_path):
    parts=('model','optim','svcolor');create(tmp_path,1000,parts);create(tmp_path,2000)
    assert retain_checkpoints(tmp_path,2000,required=parts)==[]
    create(tmp_path,2000,('svcolor',));retain_checkpoints(tmp_path,2000,required=parts)
    assert not (tmp_path/'iter001000_svcolor.pt').exists()
    assert len(list(tmp_path.glob('*.pt')))==3
