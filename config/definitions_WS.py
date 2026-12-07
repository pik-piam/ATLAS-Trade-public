"""
WorldSteel-specific definitions and mappings for steel trade and production data.
Generated from Worldsteel HS code mapping data and BACI HS92 data.
"""

# =========================
# HS6 TO WORLDSTEEL PRODUCTION MAPPINGS
# =========================

P02_ingots = [720610, 720690, 721810, 722410]
P03_ccast = [720711, 720712, 720719, 720720, 721890, 722490]
P11_tracks = [730210, 730230, 730240, 730290]
P12_heavysec = [721631, 721632, 721633, 721640, 721650]
P13_lightsec = [721610, 721621, 721622, 722240, 722870]
P14_rebar = [721310, 721420]
P15_hotrollnonrebar = [721410, 721430, 721440, 722210, 722810, 722820, 722830, 722840, 722860, 722880]
P16_wirerod = [721320, 721331, 721339, 721350, 722100, 722710, 722720, 722790]
P17_hotrolledplate = [720842, 720843, 720844, 720845,  721921, 721922, 721923, 721924, 720851, 720852, 720853, 720854] #720851, 720852, 720853, 720854 not in BACI but otherwise relevant codes for hotrolled plate
P18_hotrolledcoil = [720821, 720822, 720823, 720824, 720890, 721113, 721114, 721119, 721911, 721912, 721913, 721914, 721990, 722011, 722012, 722090, 722530, 722540, 722691] # 721113, 721114 not in BACI but otherwise relevant codes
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
NA_long = NA_coldrolled_long + NA_wire + [730110, 730120] # Adding hotrolled piling products, as they are not covered by the hotrolled long category but are relevant long products
P01_crude = P02_ingots + P03_ccast + P04_licast
P09_hotrolled_long = P11_tracks + P12_heavysec + P13_lightsec + P14_rebar + P15_hotrollnonrebar + P16_wirerod
P10_hotrolled_flat = P17_hotrolledplate + P18_hotrolledcoil + P19_elsheet
P08_hotrolled = P09_hotrolled_long + P10_hotrolled_flat
P23_tubular = P24_seamlesstubes + P25_weldedtubes
T05_06_longprod = P09_hotrolled_long + NA_long
T07_08_flatprod = P10_hotrolled_flat + NA_flat + P20_tinmill + P21_othersheet_metcoat + P22_othersheet_nonmetcoat
T09_10_tubeprod = P23_tubular + [730711, 730719, 730721, 730722, 730723, 730729, 730791, 730792, 730793, 730799] # Adding specific HS6 codes for stainless pipes that are not covered by the general pipe categories but are relevant tube products: 730711, 730719,
T01_02_finished = T05_06_longprod + T07_08_flatprod + T09_10_tubeprod
T03_04_ingots = P03_ccast + P02_ingots
T11_12_pigiron = P26_pigiron
T13_14_driron = P27_driron
T15_16_ironore = P28_ironore
T17_18_scrap = NA_scrap

# =========================
# HS6 TO WORLDSTEEL PRODUCTION CATEGORY DICTIONARY
# =========================

# Individual (specific) categories - processed first, no overwrites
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
    "seamlesstubes": P24_seamlesstubes,
    "weldedtubes": P25_weldedtubes,
    "pigiron": P26_pigiron,
    "driron": P27_driron,
    "ironore": P28_ironore,
}

# Composite (aggregate) categories - processed second, only for codes not yet mapped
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




# =========================
# TRANSPORT COSTS HS4 TO WORLDSTEEL PRODUCTION MAPPINGS
# =========================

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
NA_long_HS4 = NA_coldrolled_long_HS4 + NA_wire_HS4 + [7301] # Adding hotrolled piling products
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


# =========================
# UTILITY FUNCTION: EXTRACT HS4 CODES USED
# =========================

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

