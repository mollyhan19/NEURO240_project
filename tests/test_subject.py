"""Position selection, padding and cleanup checks; no checkpoint required."""
import pytest
import torch

from tests.test_interventions import Toy
from src.interventions import intervene


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_explicit_position_and_batch_order(layer):
    torch.manual_seed(0)
    model = Toy()
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    choose = lambda ids, mask: [0 if row[0] == 1 else 1 for row in ids.tolist()]
    base = model(input_ids=ids, attention_mask=mask)
    with intervene(model, layer, lambda h: h + 5, positions=choose) as stats:
        edited = model(input_ids=ids, attention_mask=mask)
    expected = base.clone(); expected[0, 0] += 5; expected[1, 1] += 5
    torch.testing.assert_close(edited, expected)
    assert stats['edit_l2'] == [10., 10.]
    with intervene(model, layer, lambda h: h + 5, positions=choose):
        swapped = model(input_ids=ids.flip(0), attention_mask=mask.flip(0))
    torch.testing.assert_close(swapped.flip(0), expected)
    torch.testing.assert_close(model(input_ids=ids, attention_mask=mask), base)
    assert not model._forward_pre_hooks


@pytest.mark.parametrize('positions', [lambda ids, mask: [2, 1], lambda ids, mask: [-1, 1],
                                       lambda ids, mask: [0.5, 1.], lambda ids, mask: [1]])
def test_invalid_positions_cleanup(positions):
    model = Toy()
    with pytest.raises(ValueError, match='Positions'):
        with intervene(model, 1, lambda h: h, positions=positions):
            model(input_ids=torch.tensor([[1, 2, 0], [3, 4, 5]]),
                  attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]))
    assert not model._forward_pre_hooks and not model.blocks[0]._forward_hooks


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_joint_simultaneous_and_overlap(layer):
    from src.interventions import intervene_many
    model=Toy()
    ids=torch.tensor([[1,2,0],[3,4,5]])
    mask=torch.tensor([[1,1,0],[1,1,1]])
    base=model(input_ids=ids,attention_mask=mask)
    positions=lambda ids,mask: {'subj':[1,1], 'last':mask.sum(1).long()-1}
    with intervene_many(model,layer,{'subj':lambda h:h+2,'last':lambda h:h+7},positions) as stats:
        result=model(input_ids=ids,attention_mask=mask)
    expected=base.clone(); expected[0,1]+=2; expected[1,1]+=2; expected[1,2]+=7
    torch.testing.assert_close(result,expected)
    assert stats['n_edited_tokens']==[1,2]
    torch.testing.assert_close(torch.tensor(stats['edit_l2']),torch.tensor([4.,212.**.5]))
    torch.testing.assert_close(model(input_ids=ids,attention_mask=mask),base)
    assert not model._forward_pre_hooks


def test_joint_exception_removes_hooks():
    from src.interventions import intervene_many
    model=Toy()
    with pytest.raises(ValueError,match='Nonfinite'):
        with intervene_many(model,1,{'a':lambda h:h*float('nan')},lambda ids,m:{'a':[0]}):
            model(input_ids=torch.tensor([[1,2]]),attention_mask=torch.tensor([[1,1]]))
    assert not model._forward_pre_hooks and not model.blocks[0]._forward_hooks
