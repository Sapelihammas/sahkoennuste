# Experimental Nordic flow-based capacity feature (not deployed)

Potential source: the Nordic Publication Tool's documented JAO WebAPI,
endpoint preliminaryDomain, actual Finland NetPosition_FI monitoring row.
Official handbook: https://publicationtool.jao.eu/PublicationHandbook/Nordic_PublicationTool_Handbook_v1.5.pdf

The signed minimum net position describes the potential maximum net import,
not realized imports or available firm reserve. Do not sum a zone's mutually
dependent border capacities or include virtual zones FI_FS and FI_EL.

## Timing, methodology, licensing
- Freeze the issue at 08 UTC, target following Finnish calendar day only.
  Require all four 15-minute positions per hour. Historical lastModifiedOn
  is only an as-of proxy; the latest API value cannot establish the previous
  vintage. Late/partial values stay missing. Do not fill with the final domain.
- Compare on identical chronological matched validation and test pairs;
  leave previous predictions unchanged when new data is unavailable. Use
  only prior validation for risk threshold selection; no automatic adoption.
- Use the existing original regional-price models as control. Derived
  capacities, history, private market model parameters, benchmark metrics,
  and individual outputs are intentionally absent from the public repo.
- JAO terms https://www.jao.eu/terms-conditions permit limited legitimate
  internal/research use but restrict automated collection and redistribution,
  including derived content. Do not run any automated new downloads or
  snapshots until JAO confirms authorized use; no scheduled workflow.
  The original experimental code explicitly disables network access by default.
- Source-internal local-only working directory: experiments/jao_private.
  Never commit its contents, nor copy private results to Pages or artifacts.
- For longer horizons evaluate the separate November 2026 Nordic RCC
  week-/month-ahead forecasted flow-based domains through NUCS, after
  checking terms. Such scenario estimates are not tomorrow's cleared capacity.
  https://nordic-rcc.net/nordic-rcc-and-tsos-publish-first-forecasted-flow-based-domains-through-nucs-27-november-2026/
