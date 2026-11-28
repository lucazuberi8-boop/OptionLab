"""Tab 7 — why this tool: need, existing alternatives and a comparison with an AI assistant."""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

from optionlab.ai_comparison import ai_prompt, ai_reference
from optionlab.config import DATE
from optionlab.market_data import Market
from optionlab.position import Position
from optionlab.ui import reading, show_table


SOURCES = [
    ("1", "Bryzgalova, S., Pavlova, A. & Sikorskaya, T. (2023). Retail Trading in Options and the Rise of "
          "the Big Three Wholesalers. *The Journal of Finance*, 78(6), 3465–3514.",
     "https://doi.org/10.1111/jofi.13285"),
    ("2", "Israelov, R. (2019). Pathetic Protection: The Elusive Benefits of Protective Puts. "
          "*The Journal of Alternative Investments*, Winter 2019.",
     "https://www.aqr.com/insights/research/white-papers/"
     "pathetic-protection-the-elusive-benefits-of-protective-puts"),
    ("3", "U.S. Securities and Exchange Commission, Office of Investor Education and Assistance. "
          "Stop, Stop-Limit, and Trailing Stop Orders – Investor Bulletin. 13 July 2017, updated 18 August 2026.",
     "https://www.investor.gov/introduction-investing/general-resources/news-alerts/"
     "alerts-bulletins/investor-bulletins-15"),
    ("4", "The Options Industry Council (OCC). Protective Put (Married Put). Accessed 28 November 2026.",
     "https://www.optionseducation.org/strategies/all-strategies/protective-put-married-put"),
    ("5", "OptionStrat. Features, FAQ and Protective Put strategy builder. Accessed 28 November 2026.",
     "https://optionstrat.com/features"),
    ("6", "Hull, J. C. *Options, Futures, and Other Derivatives*, 9th edition, Pearson. "
          "Chapter 15, The Black–Scholes–Merton Model.", ""),
]


def render(p: Position, m: Market, scenario: dict) -> None:
    """Decision sentence, evidence of need, alternatives and the AI comparison."""
    st.markdown("### Who is this for, and what already exists?")
    reading(
        "<b>For</b> a retail investor who owns shares and fears a fall in the price, <b>OptionLab helps "
        "decide</b> whether to buy a protective put and at which strike, <b>using</b> daily Yahoo Finance "
        "prices, the Black–Scholes–Merton price of the put and a Taylor (Delta–Gamma) approximation checked "
        "against full repricing. <b>Compared with</b> a stop-loss order, a strategy guide or an options "
        "profit calculator, <b>it contributes</b> a side-by-side comparison with the unhedged position on "
        "the user's own shares, in which every number can be traced from the source prices through the "
        "formula to the result."
    )
    st.caption("The same calculation covers the mirror case, chosen in the sidebar: shares sold short, "
               "protected by a call against a rise in the price. There the free alternative is a "
               "buy-stop order, which has the same absence of a price guarantee [3].")

    st.markdown("#### 1. Evidence of need")
    st.markdown(
        "- **Retail investors trade options on a large scale and lose money on average.** A study in "
        "*The Journal of Finance* documents the rapid growth of retail trading in US options, finds that "
        "retail investors favour cheap weekly options with an average bid–ask spread of 12.6%, and "
        "concludes that they lose money on average [1]. Costs matter, so the cost of a hedge should "
        "be seen before buying it.\n"
        "- **A protective put is not free insurance.** Israelov finds that, in the typical case, puts are "
        "far less effective at reducing drawdowns than simply holding fewer shares, because of what they "
        "cost and because falls rarely line up with the option's life [2]. Whether to hedge, and at which "
        "strike, is therefore a real trade-off between cost and protection.\n"
        "- **The usual free alternative does not guarantee a price.** The SEC warns that the stop price "
        "of a stop-loss order is only a trigger: the sale can happen well below it, and a brief intraday "
        "dip can trigger it [3]."
    )

    st.markdown("#### 2. Existing alternatives")
    st.markdown(
        "| Alternative | What it already does well | What it leaves to the investor |\n"
        "|---|---|---|\n"
        "| **Stop-loss order** (established practice) [3] | Free, simple, no premium to pay, available "
        "at most brokers. | No guaranteed selling price; the position is sold, so a rebound is missed. |\n"
        "| **OIC strategy guide**, Protective Put (published method) [4] | Authoritative and free. Gives the "
        "purpose, the maximum-loss formula (share price − strike + premium) and the break-even. | Formulas "
        "only: no calculation on the investor's own share, strike and date, and nothing before expiry. |\n"
        "| **OptionStrat** profit calculator (existing tool) [5] | Market option quotes (delayed 15 minutes "
        "in the free version), cost, maximum loss, break-even and a profit table by price and date. Uses an "
        "American pricing model, which suits listed share options better than ours. | Its feature list "
        "shows results, not the calculation behind them; several analytics are reserved for paying members. |\n"
        "| **OptionLab** (this tool) | Shares alone against shares plus put, on the user's own position; "
        "every formula shown with its numbers; data source and cleaning visible; error of the Delta / Gamma "
        "shortcut measured. | European model on closing prices: it underestimates listed put premiums "
        "(quantified in Validation & limits) and is not real time. |"
    )
    st.caption("We do not claim that OptionLab is more accurate than these tools. Its contribution is "
               "that the comparison and the calculation can be inspected.")

    st.markdown("#### 3. What is established and what is not")
    st.markdown(
        "- **Researched facts:** the three findings above and the features of the alternatives, each "
        "from the cited source.\n"
        "- **Assumptions:** that an investor deciding on a hedge wants to see the calculation, and that "
        "the protection is held for a few months.\n"
        "- **Not tested:** no user interview has been carried out. The existence of alternatives does not "
        "show that investors would adopt or pay for this tool. The paid features of OptionStrat were "
        "not tried."
    )

    st.markdown("#### 4. The same problem given to an AI assistant")
    st.write("Copy this prompt into a general-purpose AI assistant. It contains exactly the inputs "
             "currently set in the tool, including the scenario of the Scenario tab.")
    prompt = ai_prompt(p, scenario, len(m.returns))
    st.code(prompt, language=None, wrap_lines=True)
    reference = ai_reference(p, scenario)
    st.markdown("**OptionLab's answers, to check the assistant's response against:**")
    show_table(reference)
    st.markdown(
        "**What a knowledgeable person still has to do with an AI assistant**\n"
        "- **Specify:** the volatility and how it was estimated (the assistant cannot see the price "
        f"history), the day count (days / 365), European exercise, one {p.opt} per share, and whether the "
        "premium paid is the model price or a quote.\n"
        f"- **Verify:** the values of N(d₁) and N(d₂) and the {p.opt} price to the cent, the sign of Delta, "
        "and that the scenario result subtracts the premium paid. Arithmetic done in text can slip.\n"
        "- **Interpret:** a price is not a decision. The cost has to be set against the cap on the loss "
        f"and the price {p.beyond} which the {p.opt} pays for itself.\n\n"
        "If the assistant's numbers match, that should be reported as such. What the tool then adds is "
        "repeatability (change the strike and everything updates), traceable data, scenario controls and "
        "assumptions that stay visible."
    )
    today = datetime.now(timezone.utc).strftime(DATE)
    answers = "\n".join(f"| {q} | {name} | {value} |" for q, name, value in reference.itertuples(index=False))
    record = (
        f"# AI comparison record\n\n- Date: {today}\n- Assistant and model: \n\n## Prompt\n\n{prompt}\n\n"
        f"## OptionLab's answers\n\n| Question | Quantity | OptionLab's answer |\n|---|---|---|\n{answers}\n\n"
        "## Assistant's response\n\n\n## Check\n\n| Quantity | Assistant | OptionLab | Match? |\n|---|---|---|---|\n"
    )
    st.download_button("↓ Download the prompt and OptionLab's answers (Markdown)", record.encode("utf-8"),
                       file_name=f"optionlab_ai_comparison_{p.ticker}.md", mime="text/markdown")

    st.markdown("#### Sources")
    st.markdown("\n".join(
        f"{key}. {text}" + (f" [{url}]({url})" if url else "") for key, text, url in SOURCES
    ))
