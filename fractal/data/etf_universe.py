"""The watchlist for the Risk Range dashboard and newsletter.

Mostly ETFs, plus the highest dollar-volume S&P 500 single names. They are kept in
separate lists because they are maintained separately, but the report treats them
identically -- the model does not care whether a symbol is a fund or a stock.

Kept separate from `universe.py` (the Hedgeye-native macro list) because this is a
user-supplied working list that changes independently.

`ML PX` in the source list is a typo for MLPX (Global X MLP & Energy
Infrastructure). It is corrected here rather than silently dropped.

GXG in the source list is carried as COLO: Global X MSCI Colombia stopped printing
under GXG on 2026-07-17 and now trades as COLO, which is also the symbol Hedgeye
and Similar Set use for it.

NCLD (Roundhill Neocloud) listed on 2026-08-06, so it carries well under the 80
bars `signals.evaluate` requires and is skipped as "no usable history" until
around 2026-11-27, its 80th session. It is carried from now so that it starts
scoring on its own the session it qualifies, rather than being remembered later.
"""
from __future__ import annotations

RAW = """
AAAU, AQWA, ARKG, ARKK, ARKQ, BBN, BDRY, BNO, BUG, BUXX, BWET, CANE, CIBR, CLOX,
CARZ, CLOZ, COPX, CORN, CPER, DBC, DESK, DRAM, DUST, EDEN, EEM, EIS, EPU, EPHE, EWA,
EWC, EWG, EWH, EWI, EWJ, EWJV, EWN, EWO, EWQ, EWS, EWY, EWZ, EWZS, EWW, EZA, EFNL,
EMXC, ENZL, FCG, FUTY, FXB, FXC, FXE, FXI, FXY, GDX, GDXJ, GDXU, GII, GLD, GLIN,
GREK, GRNY, COLO, HBDC, HYG, IAK, IBIT, IEF, IGV, IHF, IIGD, INDA, INDY,
ITA, ITB, IWC, IWO, IWM, IVOL, IVES, IDX, JETS, JNK, JPXN, KEMX, KRE, KSA,
KWEB, KWT, LIT, LQD, MAGS, MTBA, NCLD, NIKL, NLR, OIH, PALL, PBD, PINK, PJP,
PPLT, PSP, PSCU, PSCC, PSCD, PSCH, QQQ, QTUM, RSP, SCJ, SHY, SIL, SILJ,
SKYY, SLV, SLX, SMH, SMIN, SOXL, SPMO, SOYB, SPLV, SPY, SRUUF, TBIL, TAN, TLT, TUR, UAE,
UGA, UNG, UUP, URA, USO, WEAT, WGMI, WOOD, XHE, XLF, XLI, XLK, XLP, XLU,
XLE, XBI, XLRE, XLV, XLY, XLG, XOP, XRT, XTL, YCS
"""

# Single names: the highest daily dollar-volume S&P 500 constituents, plus any
# individually requested symbol. SBSW (Sibanye Stillwater) is one of the latter --
# a NYSE-listed South African PGM miner, not an index member. Berkshire is carried
# as BRK-B: the data feed does not recognise the BRK.B form.
#
# NOTE for anyone editing the blocks below: _parse() only splits on commas. It
# does NOT strip comments, so a "#" line placed INSIDE one of these triple-quoted
# strings becomes a garbage ticker rather than a comment. Notes go here, above.
#
# BE, VRT and MELI were added on request 8 Nov 2026, and each was checked against
# the feed before being trusted: BE is Bloom Energy Corporation (NYSE, fuel
# cells), VRT is Vertiv Holdings (NYSE, data-centre power and cooling) and MELI
# is MercadoLibre (NASDAQ, LatAm e-commerce and fintech). All three carry 1506
# bars, so none is flagged `young`.
# Two reading notes. BE and VRT are AI-buildout INFRASTRUCTURE, not chips -- the
# semiconductor cluster is the wrong comparison set for them; CEG, VST, TLN and
# NEE are closer. And MELI trades near $1,500, several times anything else in
# this block, so it dominates any chart that plots dollar levels unscaled.
#
# CDNS and SNPS were added on request 8 Nov 2026, and likewise checked against
# the feed: CDNS is Cadence Design Systems, Inc. and SNPS is Synopsys, Inc.,
# both NASDAQ, USD, 1506 bars, neither flagged `young`. They are the two EDA
# names -- chip DESIGN software, not chips -- so they sit between the
# semiconductor cluster (SMH, SOX, and the single names) and software (IGV),
# and each other is the closest comparison either one has. Expect them to
# correlate with semis in direction while carrying software-like margins, which
# is why neither group's range width is a good prior for theirs.
#
# DELL, VALE and KSPI were added 13 Nov 2026 after auditing the IBKR account
# against this universe: every position in the book should be scoreable, and
# these four plus EWZS were held without being carried. Each was checked
# against the feed first. DELL is Dell Technologies Inc. (NYSE, USD, 1506
# bars), VALE is VALE S.A. (NYSE, USD, 1506 bars -- the Brazilian iron-ore ADR,
# NOT Vale Indonesia or any of the other Vales), and KSPI is Joint Stock
# Company Kaspi.kz (NASDAQ, USD -- the Kazakh payments and marketplace ADR).
# Two notes. KSPI carries 708 bars, not 1506: it listed in 2024. That clears
# the `young` test comfortably (bars < 3 * 64 = 192), so it is NOT flagged, and
# the EWMA sigma at lam=0.94 only looks back weeks -- but it has never traded
# through a full risk-off cycle in this dataset, so its RANGE is calibrated on
# a benign sample. And DELL is in the book as a Mar19'27 500 call with no
# shares, so the single-name row prices the underlying, not the position.
#
# EWZS was added at the same time, to `intl` rather than here: it is the
# iShares MSCI Brazil Small-Cap ETF (NASDAQ/NGM, USD, 1506 bars), the
# small-cap sibling of EWZ, which the universe already carries. Read the two
# together -- the spread between them is the Brazil size factor, and neither
# one's range width is a good prior for the other's.
#
# BUG was added 13 Nov 2026 on request, to `thematic`: Global X Cybersecurity
# ETF (NASDAQ/NGM, USD, 1506 bars). It is NOT an IBKR holding -- it was asked
# about separately. The universe already carries CIBR (First Trust
# Nasdaq Cybersecurity), so these two are each other's closest comparison and
# should be read as a pair; where they disagree, the disagreement is index
# construction, not the sector.
#
# PANW and FTNT were added 27 Nov 2026 on request, to `stock`: Palo Alto Networks
# (NASDAQ/NGS, USD, 1262 bars) and Fortinet (NASDAQ/NGS, USD, 1262 bars). PANW is an
# IBKR holding and had been running UNSCORED -- nothing watched it, no alert could
# fire on it, and its levels had to be computed by hand whenever it came up. Both
# have five full years of history, so neither is young and the RANGE is calibrated on
# a real sample.
#
# These two make cybersecurity the most densely covered theme in the book: CIBR and
# BUG at the index level, CRWD, PANW and FTNT as single names. That is deliberate --
# it is where the IBKR exposure sits -- but read the single names against the two
# ETFs, not against each other. A single name carries idiosyncratic risk the index
# diversifies away, so a wider RANGE on PANW than on CIBR is construction, not a
# signal, and three names agreeing is not three pieces of evidence.
#
# B, NEM and GDXU were added 27 Nov 2026 on request -- all three IBKR holdings that
# had been running unscored. B and NEM are gold miners and go in `stock` (1262 bars
# each); GDXU joins GDX and GDXJ in `commodity` (1262 bars).
#
# GDXU IS 3x LEVERAGED, measured not assumed: its daily return regresses on GDX at
# beta 3.04 with correlation 0.998 over the last 500 sessions. Median daily sigma is
# 8.61% against GDX's 2.77%, annualised 138% against 45% -- the HIGHEST-volatility
# name in the universe, above SOXL's 7.12%. Its RANGE is therefore wide in percent
# terms by construction and is NOT comparable to GDX's; read it against GDX, and
# remember the VIX unit sizing does not know about single-name leverage, so one unit
# of GDXU carries roughly three units of miner risk.
#
# These four plus GDX/GDXJ, SBSW and HL make gold miners the second dense cluster
# here, and the correlations say to treat it as one position: B/NEM/GDX/GDXU sit at
# 0.86-1.00 to each other, GDXU vs GDX is 1.00 to two decimals. GLD is looser at
# 0.77-0.85, so the metal is a genuinely different read from the miners; the miners
# are not different reads from each other.
#
# GEV (GE Vernova) was added 1 Dec 2026 on request. It carries 673 bars -- it only
# began trading 27 Mar 2024 on the GE spin-off, which is short for this universe but
# comfortably past the 192-bar young-history guard, so it scores normally.
#
# It is NOT a utility, and the correlations are emphatic about it: over the last 500
# sessions GEV vs XLU is 0.23 and vs NEE is -0.03. It trades with the electrical-
# equipment and AI-datacentre complex instead -- VRT 0.73, VST 0.65, TLN 0.61,
# CEG 0.56, BE 0.53 -- and with SOXL at 0.64, higher than either utility measure.
# Read it against VRT and the power producers, never against XLU or FUTY. Its two
# closest comparables of all, ETN at 0.74 and PWR, are not in the universe at all.
#
# Volatility sits with the power producers too, not with the utilities: median daily
# move 1.87% (56% annualised), against CEG 1.88%, TLN 1.89%, VST 2.01% -- and XLU
# 0.63%. One unit of GEV is therefore a power-producer-sized risk, not a utility-
# sized one, and its RANGE width should be read on that scale.
STOCKS = """
NVDA, AAPL, MSFT, AMZN, GOOGL, GOOG, AVGO, META, TSLA, BRK-B, MU, LLY, JPM, WMT,
AMD, V, JNJ, XOM, MA, INTC, ABBV, PLTR, BAC, GS, ORCL, CSCO, COST, CVX, KO, LRCX, CAT,
AMAT, SNDK, SBSW, SNOW, HL, BURL, TER, DAL, APP, LFST, CRWD, NYT, KR, LULU,
MICC,
DKS, JMKE, SHAK, AEO, ABNB, NOK, NKE,
BE, VRT, MELI,
CDNS, SNPS,
DELL, VALE, KSPI,
PANW, FTNT,
B, NEM,
GEV,
MPC, VLO, DINO, VG, GEL, AR, DAR, RRC, MPLX, PSX, SHEL, DVN, COP, PR, CVI, PBR, PBF, CEG, TLN, TGS, PAM, YPF, DK, BP, MTDR, CHRD, XIFR, DKL, VST, ENB, TRP, NEE
"""


# Volatility indices. Not tradeable, so they never raise a buy/sell signal -- they
# are carried for market context. Bearish TRADE and TREND on both is falling
# volatility, which is supportive for risk assets.
INDICES = """
VIX, VXN, MOVE, GVZ, OVX
"""

# Macro reference: the indices, yields, currencies and spot commodities Hedgeye
# publish under "Our Levels" in the Early Look. Carried for the same reason the
# volatility indices are -- they frame everything else and several are not
# directly tradeable at all (a yield has no shares). They take levels and a TREND
# direction but never a buy or sell instruction.
MACRO = """
SPX, COMPQ, RUT, SOX, NIKK, DAX, SSEC, KOSPI,
UST2Y, UST10Y, UST30Y,
USD, WTIC, NATGAS, GOLD, COPPER, SILVER
"""

# Display ticker -> data-feed symbol, where they differ.
YF_MAP = {"VIX": "^VIX", "VXN": "^VXN", "MOVE": "^MOVE",
          "GVZ": "^GVZ", "OVX": "^OVX",
          "SPX": "^GSPC", "COMPQ": "^IXIC", "RUT": "^RUT",
          # The index, not the ETF: SOXX is the iShares fund and is a tradeable
          # name, while ^SOX is the PHLX index itself, which is what belongs on
          # the macro block alongside SPX and COMPQ.
          "SOX": "^SOX", "NIKK": "^N225",
          "DAX": "^GDAXI", "SSEC": "000001.SS", "KOSPI": "^KS11",
          # Yahoo quotes these as the yield itself, not a price, so the "range"
          # around them is a range in basis points rather than in dollars.
          # ^FVX is the FIVE-year yield, not the two -- it was mapped to UST2Y and
          # the newsletter dutifully printed "5-Year" against a row labelled 2Y.
          # Its replacement, the CBOT micro yield future 2YY=F, fixed the tenor but
          # is barely quoted: 30 zero-change days in 60, nine straight sessions
          # pinned at 4.1700, and 0.110 correlation with the 5-year on daily
          # changes. It read 4.2000 against a true 4.3609 and understated 2s10s by
          # 19bp. UST2Y now comes from FRED DGS2, the constant-maturity series.
          "UST2Y": "FRED:DGS2", "UST10Y": "^TNX", "UST30Y": "^TYX",
          # Dutch TTF gas (European benchmark) was carried here as TTF=F and
          # removed on 3 Nov 2026. The symbol is RIGHT -- Yahoo resolves it to
          # "Dutch TTF Natural Gas Calendar", EUR, on NYMEX -- but the feed
          # serves exactly ONE bar, so the name could never clear the 80-bar
          # minimum in evaluate() and silently vanished from every dashboard it
          # was supposedly on. A roster entry that cannot ever score is worse
          # than no entry: it costs a fetch per run and reads as coverage.
          #
          # Checked before removing it, so nobody spends the afternoon again:
          # TTE=F is an unnamed ALTSYMBOL, FGP.L is FirstGroup plc (a UK bus
          # company), UNG is Henry Hub in a fund wrapper, and FRED's European
          # series PNGASEUUSDM is MONTHLY IMF data running two months behind --
          # none of them is Dutch TTF at a daily frequency. The stale cache
          # files TTF.csv (a delisted Korean listing, last bar 2022) and
          # TTF-USD.csv (a crypto token at 2e-05) are leftovers from an earlier
          # round of the same search and have been deleted.
          #
          # Re-add it the day a daily feed exists, not before.
          "USD": "DX-Y.NYB", "WTIC": "CL=F", "NATGAS": "NG=F",
          "GOLD": "GC=F", "COPPER": "HG=F", "SILVER": "SI=F"}

MACRO_NAMES = {
    "SPX": "S&P 500", "COMPQ": "NASDAQ Composite", "RUT": "Russell 2000",
    "SOX": "PHLX Semiconductor",
    "NIKK": "Nikkei 225", "DAX": "German DAX", "SSEC": "Shanghai Composite",
    "KOSPI": "KOSPI (South Korea)",
    "UST2Y": "2-Year US Treasury Yield", "UST10Y": "10-Year US Treasury Yield",
    "UST30Y": "30-Year US Treasury Yield", "USD": "US Dollar Index",
    "WTIC": "WTI Crude Oil", "NATGAS": "US Natural Gas (Henry Hub)",
    "GOLD": "Gold Spot",
    "COPPER": "Copper Spot", "SILVER": "Silver Spot"}


def yf_symbol(ticker):
    return YF_MAP.get(ticker, ticker)


def is_index(ticker):
    return ticker in _parse(INDICES)


def is_macro(ticker):
    """Reference instrument: levels and a direction, never a position."""
    return ticker in _parse(MACRO)


# Grouping for the dashboard and newsletter. Anything unlisted falls to "other".
def _parse(block):
    return [x.strip().upper() for x in block.replace("\n", " ").split(",")]


GROUPS = {
    "us_equity":    ["SPY", "QQQ", "RSP", "IWM", "IWC", "IWO", "MAGS", "SPLV", "SPMO",
                     "XLG", "GRNY"],
    "us_sector":    ["XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLRE", "XLV", "XLY", "XRT",
                     "XTL", "XHE", "XOP", "ITA", "ITB", "IAK", "IHF", "PJP", "KRE",
                     "JETS", "OIH", "PSP", "DESK", "FUTY"],
    "us_smallcap":  ["PSCU", "PSCC", "PSCD", "PSCH"],
    "thematic":     ["ARKG", "ARKK", "ARKQ", "CARZ", "CIBR", "BUG", "SKYY", "QTUM", "DRAM", "XBI",
                     "LIT", "TAN", "URA", "NLR", "NIKL", "IVES", "WGMI", "SMH", "IGV", "NCLD",
                     # SOXL is Direxion's 3x daily semiconductor bull fund, added on
                     # request 4 Nov 2026. Leverage is not new here (DUST is 2x bear,
                     # YCS 2x inverse yen), but 3x is the most in the book: its sigma,
                     # and therefore its RANGE width, scales with the leverage, so the
                     # band is wide in percent terms by construction and is NOT
                     # comparable to SMH's. Read it against SMH, not against the rest
                     # of the thematic group.
                     "SOXL",
                     "AQWA", "PBD", "PINK", "WOOD", "SLX", "GII"],
    "intl":         ["EEM", "EMXC", "KEMX", "EWA", "EWC", "EWG", "EWH", "EWI", "EWJ", "EWJV",
                     "EWN", "EWO", "EWQ", "EWS", "EWY", "EWZ", "EWZS", "EWW", "EZA", "EFNL",
                     "EDEN", "EIS", "EPU", "EPHE", "ENZL", "GREK",
                     "COLO", "GLIN", "INDA", "INDY", "SMIN", "IDX", "JPXN", "SCJ",
                     "KSA", "KWT", "TUR", "UAE", "FXI", "KWEB"],
    "commodity":    ["GLD", "AAAU", "SLV", "SIL", "SILJ", "GDX", "GDXJ", "GDXU", "DUST",
                     "PALL", "PPLT", "CPER", "COPX", "SRUUF", "DBC", "USO", "BNO", "UGA",
                     "UNG", "FCG", "CORN", "WEAT", "SOYB", "CANE", "BDRY", "BWET"],
    "fixed_income": ["TLT", "IEF", "SHY", "LQD", "HYG", "JNK", "BBN", "BUXX", "CLOX",
                     "CLOZ", "IIGD", "MTBA", "TBIL", "IVOL", "HBDC"],
    "fx_crypto":    ["UUP", "FXB", "FXC", "FXE", "FXY", "YCS", "IBIT"],
    "volatility":   ["VIX", "VXN", "MOVE", "GVZ", "OVX"],
    "macro":        _parse(MACRO),
    # Derived from the STOCKS block above rather than restated. It was a second copy
    # of the same list, so every single name added to the watchlist landed in "other"
    # until someone remembered to add it here too -- which is a grouping bug that
    # shows up in the report's counts and filter chips, not an error anyone sees.
    "stock":        _parse(STOCKS),
}


# Symbols dropped from the source list because they no longer price. Kept here as a
# record so the removal is auditable rather than invisible:
#   CHIR  Global X MSCI China Real Estate  - liquidated
#   EGPT  VanEck Egypt                     - liquidated
#   MOON  Direxion Moonshot Innovators     - liquidated
#   WNDY  Global X Wind Energy             - liquidated (FAN is the surviving wind ETF)
#   RAYC  one bar only, last 2025-11-28
#   EPG   unrecognised symbol - removed
#   PP    unrecognised symbol - removed
UNRESOLVED = {}

def all_etfs(include_unresolved: bool = False):
    """Flat, de-duplicated watchlist in declaration order: funds, then single names."""
    seen, out = set(), []
    for t in _parse(INDICES) + _parse(MACRO) + _parse(RAW) + _parse(STOCKS):
        if not t or t in seen:
            continue
        if not include_unresolved and t in UNRESOLVED:
            continue
        seen.add(t)
        out.append(t)
    return out


def group_of(ticker: str) -> str:
    for name, members in GROUPS.items():
        if ticker in members:
            return name
    return "other"
