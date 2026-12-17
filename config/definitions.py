import os
from pathlib import Path

# =========================
# 1. PATHS & CONFIGURATION
# =========================
# __file__ is repo_root/config/definitions.py
# parents[0] is repo_root/config
# parents[1] is repo_root
BASE_DIR = Path(__file__).resolve().parents[1]
BACI_FOLDER = BASE_DIR / "data" / "raw_data" / "BACI_HS92_V202601"
RAW_FOLDER = BASE_DIR / "data" / "raw_data"
OUTPUT_FOLDER = BASE_DIR / "data" / "processed_data"
FINAL_OUTPUT = BASE_DIR / "data" / "model_inputs"

REGION_MAP_PATH_RAW = os.path.join(OUTPUT_FOLDER, "Remind_H12_unm49_iso3_region_mapping.csv")

print(BASE_DIR)

# =========================
# 2. YEARS & ECONOMICS
# =========================
START_YEAR = 2015
BASE_YEAR = 2015
CONST_YEAR = 2017  # Target year for deflator

YEAR_MIN = 2015
YEAR_MAX = 2024

# BACI years (inclusive range START_YEAR to END_YEAR)
BACI_START_YEAR = 2015
BACI_END_YEAR = 2024

# Mapping of BACI years to available transport cost years
# Use this to forward/backward-fill missing transport data
# Example: {2015: 2016, 2022: 2021, 2023: 2021}
TRANSPORT_YEAR_MAPPING = {
    2015: 2016,  # Use 2016 transport costs for 2015
    2022: 2021,  # Use 2021 transport costs for 2022
    2023: 2021,  # Use 2021 transport costs for 2023
    2024: 2021,  # Use 2021 transport costs for 2024 (if needed)
}

# UNCTAD Transport Cost Parameter (choose one)
UNCTAD_TRANSPORT_COST_PARAM = 'Ad-valorem freight rate'
UNCTAD_TRANSPORT_COST_PARAM_BACKUP = 'Per-unit freight rate (US$/kg)'  # Backup if Ad-valorem is missing
# UNCTAD_TRANSPORT_COST_PARAM = 'Transport cost intensity in US$ per ton-km'
# UNCTAD_TRANSPORT_COST_PARAM = 'Transport cost intensity in US$ per 1000 $-km'
# UNCTAD_TRANSPORT_COST_PARAM = 'Per-unit freight rate (US$/kg)'

# =========================
# 2b. STEEL CATEGORY FILTER
# =========================
# Select which steel product category to use from the categorised data
# Options: 'hotrolled', 'coldrolled', 'stainless', etc.
# This filters the categorised_regional_bilateral_trade data to a single category
STEEL_CATEGORY = 'hotrolled'


# =========================
# 3. STEEL DEFINITIONS FOR DATA PROCESSING AND CATEGORIZATION
# =========================
# Broad HS Chapters to load initially
HS_CHAPTERS = [72, 73] 

# Detailed Categorization
# Note: Keys are category names, Values are lists of HS codes (HS4 or HS6)
HS_CATEGORY_MAP = {
    "raw_material": [7201, 7202, 7203, 7205],
    "scrap": [7204],
    "semi-finished": [7206, 7207, 7224],
    "flat": [7208, 7209, 7210, 7211, 7212, 7225, 7226],
    "long": [7213, 7214, 7215, 7216, 7217, 7227, 7228, 7229],
    "stainless": [7218, 7219, 7220, 7221, 7222, 7223],
    # Specific HS6 codes for stainless pipes override general pipe categories
    "stainless_hs6": [730441, 730449, 730640, 730660], 
    "pipe_and_tube": [7304, 7305, 7306, 7307],
    "structural": [7301, 7302, 7308],
    "containers_and_final": [7309, 7310, 7311, 7321, 7322, 7323, 7324],
    "industrial_hardware": [7312, 7313, 7314, 7315, 7316, 7317, 7318, 7319, 7320, 7325, 7326]
}

# =========================
# 3b. WORLDSTEEL PRODUCT DEFINITIONS
# =========================
# HS6 TO WORLDSTEEL PRODUCTION MAPPINGS

P02_ingots = [720610, 720690, 721810, 722410]
P03_ccast = [720711, 720712, 720719, 720720, 721890, 722490]
P11_tracks = [730210, 730230, 730240, 730290]
P12_heavysec = [721631, 721632, 721633, 721640, 721650]
P13_lightsec = [721610, 721621, 721622, 722240, 722870]
P14_rebar = [721310, 721420]
P15_hotrollnonrebar = [721410, 721430, 721440, 722210, 722810, 722820, 722830, 722840, 722860, 722880]
P16_wirerod = [721320, 721331, 721339, 721350, 722100, 722710, 722720, 722790]
P17_hotrolledplate = [720842, 720843, 720844, 720845,  721921, 721922, 721923, 721924, 720851, 720852, 720853, 720854]
P18_hotrolledcoil = [720821, 720822, 720823, 720824, 720890, 721113, 721114, 721119, 721911, 721912, 721913, 721914, 721990, 722011, 722012, 722090, 722530, 722540, 722691]
P19_elsheet = [722510, 722610]
P20_tinmill = [721011, 721012, 721050, 721210]
P21_othersheet_metcoat = [721020, 721039, 721041, 721049, 721060, 721090, 721260, 721229, 721230, 721250, 722590, 722699]
P22_othersheet_nonmetcoat = [721070, 721240]
P24_seamlesstubes = [730410, 730420, 730431, 730439, 730441, 730449, 730451, 730459, 730490]
P25_weldedtubes = [730511, 730512, 730519, 730520, 730531, 730539, 730590, 730610, 730620, 730630, 730640, 730650, 730660, 730690]
P26_pigiron = [720110, 720120, 720130]
P27_driron = [720310, 720390]
P28_ironore = [260111, 260112, 260120]
NA_coldrolled_flat = [720921, 720922, 720923, 720924, 720934, 720941, 720942, 720943, 720944, 720990, 721121, 721122, 721129, 721141, 721149, 721190, 721931, 721932, 721933, 721934, 721935, 722020, 722520, 722550, 722620, 722692]
NA_coldrolled_long = [721510, 721520, 721540, 721590, 721660, 721690, 722220, 722230, 722850, 7301]
NA_scrap = [720410, 720421, 720429, 720430, 720441, 720449, 720450]
NA_wire = [721711, 721712, 721713, 721719, 721733, 721739, 722300, 722910, 722920, 722990]
P04_licast = []
NA_flat = NA_coldrolled_flat + P20_tinmill + P21_othersheet_metcoat + P22_othersheet_nonmetcoat
NA_long = NA_coldrolled_long + NA_wire + [730110, 730120]
P01_crude = P02_ingots + P03_ccast + P04_licast
P09_hotrolled_long = P11_tracks + P12_heavysec + P13_lightsec + P14_rebar + P15_hotrollnonrebar + P16_wirerod
P10_hotrolled_flat = P17_hotrolledplate + P18_hotrolledcoil + P19_elsheet
P08_hotrolled = P09_hotrolled_long + P10_hotrolled_flat
P23_tubular = P24_seamlesstubes + P25_weldedtubes
T05_06_longprod = P09_hotrolled_long + NA_long
T07_08_flatprod = P10_hotrolled_flat + NA_flat + P20_tinmill + P21_othersheet_metcoat + P22_othersheet_nonmetcoat
T09_10_tubeprod = P23_tubular + [730711, 730719, 730721, 730722, 730723, 730729, 730791, 730792, 730793, 730799]
T01_02_finished = T05_06_longprod + T07_08_flatprod + T09_10_tubeprod
T03_04_ingots = P03_ccast + P02_ingots
T11_12_pigiron = P26_pigiron
T13_14_driron = P27_driron
T15_16_ironore = P28_ironore
T17_18_scrap = NA_scrap

# HS_WS_Map_Individual: Individual (specific) categories - no overwrites
HS_WS_Map_Individual = {
    "ingots": P02_ingots,
    "ccast": P03_ccast,
    "tracks": P11_tracks,
    "heavysec": P12_heavysec,
    "lightsec": P13_lightsec,
    "rebar": P14_rebar,
    "hotrollnonrebar": P15_hotrollnonrebar,
    "wirerod": P16_wirerod,
    "hotrolledplate": P17_hotrolledplate,
    "hotrolledcoil": P18_hotrolledcoil,
    "elsheet": P19_elsheet,
    "tinmill": P20_tinmill,
    "othersheet_metcoat": P21_othersheet_metcoat,
    "othersheet_nonmetcoat": P22_othersheet_nonmetcoat,
    "seamless-tubes": P24_seamlesstubes,
    "welded-tubes": P25_weldedtubes,
    "pigiron": P26_pigiron,
    "driron": P27_driron,
    "ironore": P28_ironore,
}

# HS_WS_Map_Composite: Composite (aggregate) categories
HS_WS_Map_Composite = {
    "hotrolled_flat": P10_hotrolled_flat,
    "hotrolled_long": P09_hotrolled_long,
    "hotrolled": P08_hotrolled,
    "tubular": P23_tubular,
}

HS_WS_Map_hotrolled = {
    "hotrolled": P08_hotrolled,
}

# Combined map for backwards compatibility
HS_WS_Map = {**HS_WS_Map_Individual, **HS_WS_Map_Composite}

HS_WS_Map_Trade = {
    "finished": T01_02_finished,
    "longprod": T05_06_longprod,
    "flatprod": T07_08_flatprod,
    "tubeprod": T09_10_tubeprod,
    "ingots": T03_04_ingots,
    "pigiron": T11_12_pigiron,
    "driron": T13_14_driron,
    "ironore": T15_16_ironore,
    "scrap": T17_18_scrap,
}

# TRANSPORT COSTS HS4 TO WORLDSTEEL PRODUCTION MAPPINGS
P02_ingots_HS4 = [7206, 7218, 7224]
P03_ccast_HS4 = [7207, 7218, 7224]
P11_tracks_HS4 = [7302]
P12_heavysec_HS4 = [7216]
P13_lightsec_HS4 = [7216, 7222, 7228]
P14_rebar_HS4 = [7213, 7214]
P15_hotrollnonrebar_HS4 = [7214, 7222, 7228]
P16_wirerod_HS4 = [7213, 7221, 7227]
P17_hotrolledplate_HS4 = [7208, 7219]
P18_hotrolledcoil_HS4 = [7208, 7211, 7219, 7220, 7225, 7226]
P19_elsheet_HS4 = [7225, 7226]
P20_tinmill_HS4 = [7210, 7212]
P21_othersheet_metcoat_HS4 = [7210, 7212, 7225, 7226]
P22_othersheet_nonmetcoat_HS4 = [7210, 7212]
P24_seamlesstubes_HS4 = [7304]
P25_weldedtubes_HS4 = [7305, 7306]
P26_pigiron_HS4 = [7201]
P27_driron_HS4 = [7203]
P28_ironore_HS4 = [2601]
NA_coldrolled_flat_HS4 = [7209, 7211, 7219, 7220, 7225, 7226]
NA_coldrolled_long_HS4 = [7215, 7216, 7222, 7228, 7301]
NA_scrap_HS4 = [7204]
NA_wire_HS4 = [7217, 7223, 7229]

# HS4 Composite Categories
P04_licast_HS4 = []
NA_flat_HS4 = NA_coldrolled_flat_HS4 + P20_tinmill_HS4 + P21_othersheet_metcoat_HS4 + P22_othersheet_nonmetcoat_HS4
NA_long_HS4 = NA_coldrolled_long_HS4 + NA_wire_HS4 + [7301]
P01_crude_HS4 = P02_ingots_HS4 + P03_ccast_HS4 + P04_licast_HS4
P09_hotrolled_long_HS4 = P11_tracks_HS4 + P12_heavysec_HS4 + P13_lightsec_HS4 + P14_rebar_HS4 + P15_hotrollnonrebar_HS4 + P16_wirerod_HS4
P10_hotrolled_flat_HS4 = P17_hotrolledplate_HS4 + P18_hotrolledcoil_HS4 + P19_elsheet_HS4
P08_hotrolled_HS4 = P09_hotrolled_long_HS4 + P10_hotrolled_flat_HS4
P23_tubular_HS4 = P24_seamlesstubes_HS4 + P25_weldedtubes_HS4
T05_06_longprod_HS4 = P09_hotrolled_long_HS4 + NA_long_HS4
T07_08_flatprod_HS4 = P10_hotrolled_flat_HS4 + NA_flat_HS4 + P20_tinmill_HS4 + P21_othersheet_metcoat_HS4 + P22_othersheet_nonmetcoat_HS4
T09_10_tubeprod_HS4 = P23_tubular_HS4
T01_02_finished_HS4 = T05_06_longprod_HS4 + T07_08_flatprod_HS4 + T09_10_tubeprod_HS4
T03_04_ingots_HS4 = P03_ccast_HS4 + P02_ingots_HS4
T11_12_pigiron_HS4 = P26_pigiron_HS4
T13_14_driron_HS4 = P27_driron_HS4
T15_16_ironore_HS4 = P28_ironore_HS4
T17_18_scrap_HS4 = NA_scrap_HS4


def get_used_hs4_codes():
    """
    Extract unique HS4 codes from the HS6 codes in HS_WS_Map_Individual.
    Converts HS6 codes to HS4 by dividing by 100 (extracting first 4 digits).
    This ensures transport cost filtering aligns exactly with product definitions.
    
    Returns:
    --------
    set
        Unique HS4 codes derived from HS6 definitions in HS_WS_Map_Individual
    """
    hs4_codes = set()
    
    # Iterate through all HS6 code lists in HS_WS_Map_Individual
    for category_name, hs6_codes in HS_WS_Map_Individual.items():
        for hs6_code in hs6_codes:
            try:
                hs4_code = int(hs6_code) // 100
                hs4_codes.add(hs4_code)
            except (ValueError, TypeError):
                # Skip non-numeric codes
                continue
    
    return hs4_codes



# =========================
# 4. UNCTAD CONFIGURATION
# =========================

# Years to filter from raw data
UNCTAD_YEARS = [2016, 2017, 2018, 2019, 2020, 2021]

# Calculate available transport years (from UNCTAD data)
AVAILABLE_TRANSPORT_YEARS = set(UNCTAD_YEARS)

# Years to include in the Multi-Year Weighted Average
MULTIYEAR_AVG_YEARS = [2017, 2018, 2019, 2020, 2021]

# Columns to keep from raw UNCTAD data
UNCTAD_KEY_COLUMNS = [
    "FOB value (US$)",
    "Transport expenditure (US$)",
    "Per-unit freight rate (US$/kg)",
    "Transport work in ton-km",
    "Transport work in 1000 $-km",
    "Transport cost intensity in US$ per ton-km",
    "Transport cost intensity in US$ per 1000 $-km",
    "Kilograms",
    "Ad-valorem freight rate",
    "Unit value (US$/kg)"
]

# UNM49 Codes to exclude (Regions/Aggregates)
UNCTAD_EXCLUDE_ORIG_DEST = {
    "0","0000","5100","5110","5120","5121","5122","5123","5124","5200","5210",
    "5220","5221","5222","5223","5300","5310","5320","5330","5340","5350","5400",
    "5410","5420","5430","5440","5500","5600","5702","5703","5704","5705","5706",
    "5900","1400","1410","1411","1412","1420","1430","1431","1432","1433","1434",
    "1435","1450","1460","1500","1520","1530","1540","1550","1560","1600","1601",
    "1610","1611","1612","1613","1614","1615","1620","1630","1631","1632","1633",
    "1640","1641","1642","1643","1700","2020","2370","2371","2372","2373","2374",
    "2411","2412","2413","2415","2420","2422","2423","2611","2621","2622","2623",
    "2624","2711","3412","3905","3916","3919"
}

UNCTAD_KEEP_HS4 = {

    # 25XX: Salt; sulfur; earths and stone; plastering materials, lime and cement
    "2501","2502","2503","2504","2505","2506","2507","2508","2509","2510",
    "2511","2512","2513","2514","2515","2516","2517","2518","2519","2520",
    "2521","2522","2523","2524","2525","2526","2527","2528","2529","2530",

    # 26XX: Ores, slag and ash
    "2601","2602","2603","2604","2605","2606","2607","2608","2609","2610",
    "2611","2612","2613","2614","2615","2616","2617","2618","2619","2620",
    "2621","2622","2623","2624","2625","2626","2627","2628","2629","2630",
    # 27XX: Mineral fuels, mineral oils and products of their distillation    
    "2701","2702","2703","2704","2705","2706","2707","2708","2709","2710",
    "2711","2712","2713","2714","2715","2716","2717","2718","2719","2720",
    "2721","2722","2723","2724","2725","2726","2727","2728","2729","2730",
    # 28XX: Inorganic chemicals; organic or inorganic compounds of precious metals    
    "2801","2802","2803","2804","2805","2806","2807","2808","2809","2810",
    "2811","2812","2813","2814","2815","2816","2817","2818","2819","2820",
    "2821","2822","2823","2824","2825","2826","2827","2828","2829","2830",
    # 29XX: Organic chemicals
    "2901","2902","2903","2904","2905","2906","2907","2908","2909","2910",
    "2911","2912","2913","2914","2915","2916","2917","2918","2919","2920",
    "2921","2922","2923","2924","2925","2926","2927","2928","2929","2930",
    "3003","3004", # 3003: Medicaments consisting of two or more constituents mixed together; 3004: Medicaments consisting of mixed or unmixed products for therapeutic or prophylactic uses
    # 31XX: Fertilizers
    "3101","3102","3103","3104","3105","3106","3107","3108","3109","3110",
    "3111","3112","3113","3114","3115","3116","3117","3118","3119","3120",
    "3121","3122","3123","3124","3125","3126","3127","3128","3129","3130",
    "3140","3150","3160","3170","3180","3190","3191",
    # 32XX: Tanning or dyeing extracts; tannins and their derivatives; dyes, pigments and other coloring matter; paints and varnishes; putty and other mastics; inks
    "3208","3209",
    # 39XX: Plastics and articles thereof; rubber and articles thereof
    "3901","3902","3903","3904","3905","3906","3907","3908","3909",
    "3910","3911","3912","3913","3914","3915","3916","3917","3918","3919",
    "3920","3921","3922","3923","3924","3925","3926",
    # 40XX: Rubber and articles thereof
    "4001","4002","4003","4004","4005","4006","4007","4008","4009","4010","4011","4012","4013","4014","4015","4016","4017",
    "4304", # 4304: Raw furskins (including heads, tails, paws and other pieces or cuttings thereof), unworked, or simply prepared
    # 54XX: Manufactures of wood, of cork, of straw and of plaiting materials
    "5401","5402","5404","5405","5407",
    # 55XX: Manufactures of paper and paperboard
    "5501","5503","5505","5506","5508","5509","5511","5512","5513","5514","5515",
    "5607","5608", # 5607: Twine, cordage, ropes and cables, whether or not plaited or braided; articles of twine, cordage, ropes or cables; 5608: Knotted netting of twine, cordage or rope; made-up nets
    "5703", # 5703: Carpets and other textile floor coverings, knotted
    "5902","5903", # 5902: Tire cord fabric of high tenacity yarn of nylon, polyester or other polyamides; 5903: Textile fabrics coated with plastics

    # 72XX: Iron and steel
    "7201","7202","7203","7204","7205","7206","7207","7208","7209","7210",
    "7211","7212","7213","7214","7215","7216","7217","7218","7219","7220",
    "7221","7222","7223","7224","7225","7226","7227","7228","7229","7230",
    # 73XX: Articles of iron or steel
    "7301","7302","7303","7304","7305","7306","7307","7308","7309","7310",
    "7311","7312","7313","7314","7315","7316","7317","7318","7319","7320",
    "7321","7322","7323","7324","7325","7326","7327","7328","7329","7330",

    # 74XX: Copper and articles thereof
    "7401","7402","7403","7404","7405","7406","7407","7408","7409","7410",
    "7411","7412","7413","7414","7415","7416","7417","7418","7419","7420",
    "7421","7422","7423","7424","7425","7426","7427","7428","7429","7430",
    # 75XX: Nickel and articles thereof
    "7501","7502","7503","7504","7505","7506","7507","7508","7509","7510",
    "7511","7512","7513","7514","7515","7516","7517","7518","7519","7520",
    # 76XX: Aluminum and articles thereof
    "7601","7602","7603","7604","7605","7606","7607","7608","7609","7610",
    "7611","7612","7613","7614","7615","7616","7617","7618","7619","7620",
    # 77XX: Lead and articles thereof
    "7701","7702","7703","7704","7705","7706","7707","7708","7709","7710",
    # 78XX: Zinc and articles thereof
    "7801","7802","7803","7804","7805","7806","7807","7808","7809","7810",
    # 79XX: Tin and articles thereof
    "7901","7902","7903","7904","7905","7906","7907","7908","7909","7910",
    # 80XX: Other base metals; cermets; articles thereof
    "8001","8002","8003","8004","8005","8006","8007","8008","8009","8010",
    # 81XX: Tools, implements, cutlery, spoons and forks, of base metal; parts thereof of base metal
    "8101","8102","8103","8104","8105","8106","8107","8108","8109","8110",
    "8547", # 8547: Insulated wire, cable and other insulated electric conductors; optical fiber cables
    "9003", # 9003: Frames and mountings for spectacles, goggles or the like, and parts thereof
    "9403","9405", # 9403: Other furniture and parts thereof; 9405: Lamps and lighting fittings and parts thereof
    "9506", # 9506: Articles and equipment for sports or outdoor games, not specified or included elsewhere in this chapter; swimming pools and paddling pools
    # 96XX: Miscellaneous manufactured articles
    "9606","9608","9615","9619"

}

UNCTAD_KEEP_HS2 = {hs[:2] for hs in UNCTAD_KEEP_HS4}

# =========================
# 5. HIERARCHY DEFINITIONS FOR CONSTRAINED ANALYSIS
# =========================

# ================================================================================
# P CATEGORY HIERARCHY FOR REGRESSION ANALYSIS
# ================================================================================
# Maps high-level P categories to their component P categories
# Used for least-squares regression to test hierarchical alignment

P_HIERARCHY = {
    'P01': ['P02', 'P03', 'P04'],  # Crude: ingots, ccast, licast
    'P08': ['P09', 'P10'],  # Hotrolled: long + flat
    'P09': ['P11', 'P12', 'P13', 'P14', 'P15', 'P16'],  # Hotrolled long: tracks, heavysec, lightsec, rebar, hotrollnonrebar, wirerod
    'P10': ['P17', 'P18', 'P19', 'P20', 'P21', 'P22'],  # Hotrolled flat: hotrolledplate, hotrolledcoil, elsheet, tinmill, othersheet_metcoat, othersheet_nonmetcoat
    'P23': ['P24', 'P25'],  # Tubular: seamlesstubes, weldedtubes
}

# P category descriptions for reference
P_CATEGORY_NAMES = {
    'P01': 'crude',
    'P02': 'ingots',
    'P03': 'ccast',
    'P04': 'licast',
    'P08': 'hotrolled',
    'P09': 'hotrolled_long',
    'P10': 'hotrolled_flat',
    'P11': 'tracks',
    'P12': 'heavysec',
    'P13': 'lightsec',
    'P14': 'rebar',
    'P15': 'hotrollnonrebar',
    'P16': 'wirerod',
    'P17': 'hotrolledplate',
    'P18': 'hotrolledcoil',
    'P19': 'elsheet',
    'P20': 'tinmill',
    'P21': 'othersheet_metcoat',
    'P22': 'othersheet_nonmetcoat',
    'P23': 'tubular',
    'P24': 'seamless-tubes',
    'P25': 'welded-tubes',
    'P26': 'pigiron',
    'P27': 'driron',
    'P28': 'ironore',
}

