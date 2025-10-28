from agents import Agent, Runner, input_guardrail, output_guardrail, GuardrailFunctionOutput, RunContextWrapper
from pydantic import BaseModel
from my_config import config


class PortfolioRelated(BaseModel):
    is_about_portfolio: bool
    reasoning: str


# 🧠 Improved classifier agent
checker_portfolio = Agent(
    name="Portfolio Classifier Agent",
    instructions="""
    Your task is to determine whether a user's message is related to the portfolio
    of the individual named "Awais".

    Consider a message as **portfolio-related** if it asks about any of the following:
    - Awais's skills, projects, work experience, education, or certifications.
    - His contact information, LinkedIn, GitHub, email, or social media.
    - His achievements, services, background, or professional profile.
    - Anything related to the portfolio website, portfolio presentation, or
      professional overview.

    A message is **not portfolio-related** if it:
    - Is about unrelated topics (e.g., math, politics, weather, sports, etc.)
    - Asks general or random questions that have no link to Awais’s profile.

    Respond in JSON with:
    {
      "is_about_portfolio": true/false,
      "reasoning": "short explanation of why"
    }
    """,
    output_type=PortfolioRelated,
)


@input_guardrail
async def portfolio_input_checker(ctx: RunContextWrapper, agent: Agent, input) -> GuardrailFunctionOutput:
    try:
        response = await Runner.run(checker_portfolio, input, run_config=config)
        output = response.final_output

        # 🧩 If the model is uncertain or finds it somewhat relevant, treat as portfolio-related.
        is_related = output.is_about_portfolio

        # Add soft matching — if query mentions Awais or portfolio keywords, don’t trigger.
        portfolio_keywords = [
            "awais", "project", "skill", "experience", "education", "contact",
            "portfolio", "work", "service", "about", "background", "linkedin",
            "github", "resume", "cv"
        ]
        lower_input = input.lower()
        if any(word in lower_input for word in portfolio_keywords):
            is_related = True

        return GuardrailFunctionOutput(
            output_info=output,
            tripwire_triggered=not is_related,
        )

    except Exception as e:
        # If the classifier fails, default to no tripwire
        return GuardrailFunctionOutput(
            output_info={"error": str(e)},
            tripwire_triggered=False,
        )


@output_guardrail
def portfolio_output_checker(ctx: RunContextWrapper, agent: Agent, output) -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(
        output_info="passed",
        tripwire_triggered=False,
    )
