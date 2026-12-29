import pytest

from ware_ops_algos.algorithms import PickPosition
from ware_ops_algos.domain_models import Location, StorageLocations, StorageType


def _storage():
    """Article 1 has two records at the same location."""
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(1, 1, 1, 2), Location(1, 1, 1, 3), Location(1, 2, 1, 4), Location(1, 1, 2, 6)])
    storage.build_article_location_mapping()
    return storage


def _pick(article_id, node, quantity):
    return PickPosition(order_number=1, article_id=article_id, amount=quantity, pick_node=node, in_store=quantity)


def test_take_lowers_only_the_stock_of_the_copy():
    storage = _storage()
    stock = storage.copy()
    stock.take([_pick(1, (1, 1), 4), _pick(2, (1, 1), 6)])
    assert [loc.amount for loc in stock.locations] == [0, 1, 4, 0]
    assert storage == _storage()


def test_copy_of_some_articles():
    stock = _storage().copy([2, 9])
    assert stock.locations == [Location(1, 1, 2, 6)]
    assert list(stock.article_location_mapping) == [2]


@pytest.mark.parametrize(("pick", "stock"), [
    (_pick(1, (1, 1), 6), 5), (_pick(1, (2, 1), 1), 0), (_pick(9, (1, 1), 1), 0)])
def test_more_than_the_stock_is_an_error(pick, stock):
    storage = _storage()
    with pytest.raises(ValueError, match=f"but the stock is {stock}$"):
        storage.take([pick])
    assert storage == _storage()
    storage.take([_pick(1, (1, 1), 3)])
    with pytest.raises(ValueError, match="3 of article 1 are taken from .*, but the stock is 2"):
        storage.take([_pick(1, (1, 1), 3)])
