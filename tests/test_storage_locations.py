import pytest

from ware_ops_algos.algorithms import PickPosition
from ware_ops_algos.domain_models import Location, Stock, StorageLocations, StorageType

FIRST, SECOND = Location((1, 1)), Location((1, 2))


def _storage():
    """Article 1 has two entries at the same location."""
    return StorageLocations(StorageType.SCATTERED, [
        Stock(FIRST, 1, 2), Stock(FIRST, 1, 3), Stock(SECOND, 1, 4), Stock(FIRST, 2, 6)])


def _pick(article_id, location, amount):
    return PickPosition(order_number=1, article_id=article_id, location=location, amount=amount)


def test_take_lowers_only_the_stock_of_the_copy():
    storage = _storage()
    copied = storage.copy()
    copied.take([_pick(1, FIRST, 4), _pick(2, FIRST, 6)])
    assert [entry.amount for entry in copied.stock] == [0, 1, 4, 0]
    assert storage == _storage()


def test_copy_of_some_articles():
    copied = _storage().copy([2, 9])
    assert copied.stock == [Stock(FIRST, 2, 6)]
    assert copied.stock_of(1) == copied.stock_of(9) == []


@pytest.mark.parametrize(("pick", "stock"), [
    (_pick(1, FIRST, 6), 5), (_pick(1, Location((2, 1)), 1), 0), (_pick(9, FIRST, 1), 0)])
def test_more_than_the_stock_is_an_error(pick, stock):
    storage = _storage()
    with pytest.raises(ValueError, match=f"but the stock is {stock}$"):
        storage.take([pick])
    assert storage == _storage()
    storage.take([_pick(1, FIRST, 3)])
    with pytest.raises(ValueError, match="3 of article 1 are taken from .*, but the stock is 2"):
        storage.take([_pick(1, FIRST, 3)])


def test_added_stock_is_found_and_can_be_taken():
    storage, new = _storage(), Location((4, 1))
    copied = storage.copy()
    copied.add(Stock(new, 1, 7))
    copied.take([_pick(1, new, 5)])
    assert copied.stock_of(1)[-1] == Stock(new, 1, 2)
    assert copied.locations == [FIRST, SECOND, new]
    assert storage == _storage()  # also the list of the locations


def test_empty_locations_are_kept():
    empty = Location((3, 3))
    storage = StorageLocations(StorageType.DEDICATED, [Stock(FIRST, 1, 2)], locations=[empty])
    assert storage.locations == [empty, FIRST]
    assert storage.copy().locations == [empty, FIRST]


def test_two_locations_at_one_node_have_their_own_stock():
    lower, upper = Location((1, 1), "A-01-1"), Location((1, 1), "A-01-2")
    storage = StorageLocations(StorageType.SCATTERED, [Stock(lower, 1, 1), Stock(upper, 1, 5)])
    with pytest.raises(ValueError, match="2 of article 1 are taken from A-01-1, but the stock is 1"):
        storage.take([_pick(1, lower, 2)])
    storage.take([_pick(1, upper, 2)])
    assert [entry.amount for entry in storage.stock] == [1, 3]


def test_two_locations_with_the_same_identifier_are_an_error():
    first, second = Location((1, 1), "slot 5"), Location((2, 1), "slot 5")
    message = r"two different locations have the location_id slot 5: .*\(1, 1\).*\(2, 1\)"
    with pytest.raises(ValueError, match=message):
        StorageLocations(StorageType.SCATTERED, [Stock(first, 1, 2), Stock(second, 1, 3)])
    with pytest.raises(ValueError, match=message):
        StorageLocations(StorageType.SCATTERED, [Stock(second, 1, 3)], locations=[first])
    storage = StorageLocations(StorageType.SCATTERED, [Stock(first, 1, 2)])
    with pytest.raises(ValueError, match=message):
        storage.add(Stock(second, 1, 3))
    assert storage == StorageLocations(StorageType.SCATTERED, [Stock(first, 1, 2)])
    storage.add(Stock(Location((1, 1), "slot 5"), 2, 3))  # the same location again
    assert storage.locations == [first]
