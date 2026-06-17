DATASET1_PATH = 'yjmob100k-d1.csv'
POI_PATH = 'cell_POIcat.csv'
RESULTS_DIR = 'results'

DTYPE_MAPPING = {
    'uid': 'uint32',
    'd': 'uint8',
    't': 'uint8',
    'x': 'uint16',
    'y': 'uint16'
}

GRID_SIZE = 200
TIME_SLOTS_PER_DAY = 48
TOTAL_DAYS = 75
DEFAULT_CHUNK_SIZE = 500_000
DEFAULT_MIN_WEIGHT = 2

TIME_PERIODS = {
    'morning': list(range(12, 20)),
    'midday': list(range(20, 32)),
    'evening': list(range(32, 40)),
    'night': list(range(0, 12)) + list(range(40, 48))
}

def get_weekday_days(total_days=75, start_weekday=0):
    return [d for d in range(total_days) if (d + start_weekday) % 7 not in [5, 6]]

def get_weekend_days(total_days=75, start_weekday=0):
    return [d for d in range(total_days) if (d + start_weekday) % 7 in [5, 6]]

WEEKDAY_DAYS = get_weekday_days(TOTAL_DAYS, start_weekday=6)
WEEKEND_DAYS = get_weekend_days(TOTAL_DAYS, start_weekday=6)
LOUVAIN_RESOLUTION = 1.0
RANDOM_STATE = 42

