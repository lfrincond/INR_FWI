import numpy as np


def generate_source_locations(case, nshots):
    """
    Generate source position arrays for the given acquisition side(s).

    Parameters
    ----------
    case : int
        Encodes which sides to use: 1=top, 2=left, 3=bottom, 4=right.
        Multi-digit values combine sides (e.g. 13 = top+bottom, 1234 = all sides).
    nshots : int
        Number of source positions per side. Sources are placed 20 m inward
        from each boundary edge to avoid proximity to PML absorbing layers.

    Returns
    -------
    np.ndarray of shape (nshots * num_sides, 2), dtype float32
        Column 0 = x coordinate (m), column 1 = z coordinate (m).
    """
    source_locations1 = np.empty((nshots, 2), dtype=np.float32)
    source_locations1[:, 0] = np.linspace(0., 1000, num=nshots)
    source_locations1[:, 1] = 20.

    source_locations2 = np.empty((nshots, 2), dtype=np.float32)
    source_locations2[:, 0] = 20
    source_locations2[:, 1] = np.linspace(0., 1000, num=nshots)

    source_locations3 = np.empty((nshots, 2), dtype=np.float32)
    source_locations3[:, 0] = np.linspace(0., 1000, num=nshots)
    source_locations3[:, 1] = 980.

    source_locations4 = np.empty((nshots, 2), dtype=np.float32)
    source_locations4[:, 0] = 980
    source_locations4[:, 1] = np.linspace(0., 1000, num=nshots)

    _map = {
        1: source_locations1, 2: source_locations2,
        3: source_locations3, 4: source_locations4,
        12: (source_locations1, source_locations2),
        13: (source_locations1, source_locations3),
        14: (source_locations1, source_locations4),
        23: (source_locations2, source_locations3),
        24: (source_locations2, source_locations4),
        34: (source_locations3, source_locations4),
        123: (source_locations1, source_locations2, source_locations3),
        124: (source_locations1, source_locations2, source_locations4),
        134: (source_locations1, source_locations3, source_locations4),
        234: (source_locations2, source_locations3, source_locations4),
        1234: (source_locations1, source_locations2, source_locations3, source_locations4),
    }
    if case not in _map:
        raise ValueError(f"Invalid source case {case}.")
    val = _map[case]
    return val if isinstance(val, np.ndarray) else np.concatenate(val)


def generate_receiver_coordinates(case, nreceivers, domain_size):
    """
    Generate receiver position arrays for the given acquisition side(s).

    Parameters
    ----------
    case : int
        Encodes which sides to use: 1=top, 2=left, 3=bottom, 4=right.
        Multi-digit values combine sides (e.g. 13 = top+bottom, 1234 = all sides).
    nreceivers : int
        Number of receiver positions per side. Receivers are placed exactly
        at the domain boundary (depth/distance = 0 or domain_size).
    domain_size : tuple of float
        (x_max, z_max) domain extent in metres.

    Returns
    -------
    np.ndarray of shape (nreceivers * num_sides, 2), dtype float32
        Column 0 = x coordinate (m), column 1 = z coordinate (m).
    """
    rec_coordinates1 = np.empty((nreceivers, 2), dtype=np.float32)
    rec_coordinates1[:, 1] = 0
    rec_coordinates1[:, 0] = np.linspace(0, domain_size[0], num=nreceivers)

    rec_coordinates2 = np.empty((nreceivers, 2), dtype=np.float32)
    rec_coordinates2[:, 1] = np.linspace(0, domain_size[0], num=nreceivers)
    rec_coordinates2[:, 0] = 0

    rec_coordinates3 = np.empty((nreceivers, 2), dtype=np.float32)
    rec_coordinates3[:, 1] = domain_size[0]
    rec_coordinates3[:, 0] = np.linspace(0, domain_size[0], num=nreceivers)

    rec_coordinates4 = np.empty((nreceivers, 2), dtype=np.float32)
    rec_coordinates4[:, 1] = np.linspace(0, domain_size[1], num=nreceivers)
    rec_coordinates4[:, 0] = domain_size[0]

    _map = {
        1: rec_coordinates1, 2: rec_coordinates2,
        3: rec_coordinates3, 4: rec_coordinates4,
        12: (rec_coordinates1, rec_coordinates2),
        13: (rec_coordinates1, rec_coordinates3),
        14: (rec_coordinates1, rec_coordinates4),
        23: (rec_coordinates2, rec_coordinates3),
        24: (rec_coordinates2, rec_coordinates4),
        34: (rec_coordinates3, rec_coordinates4),
        123: (rec_coordinates1, rec_coordinates2, rec_coordinates3),
        124: (rec_coordinates1, rec_coordinates2, rec_coordinates4),
        134: (rec_coordinates1, rec_coordinates3, rec_coordinates4),
        234: (rec_coordinates2, rec_coordinates3, rec_coordinates4),
        1234: (rec_coordinates1, rec_coordinates2, rec_coordinates3, rec_coordinates4),
    }
    if case not in _map:
        raise ValueError(f"Invalid receiver case {case}.")
    val = _map[case]
    return val if isinstance(val, np.ndarray) else np.concatenate(val)
