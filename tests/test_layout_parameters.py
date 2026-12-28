from ware_ops_algos.domain_models import LayoutParameters


def test_connection_points_are_unset_by_default():
    parameters = LayoutParameters(
        n_aisles=2, n_pick_locations=5, n_blocks=1, dist_top_to_pick_location=1,
        dist_bottom_to_pick_location=1, dist_pick_locations=1, dist_aisle=3, dist_start=1,
        start_location=(1, -1))
    assert parameters.start_connection_point is None
    assert parameters.end_connection_point is None
