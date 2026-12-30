"""Initialize or upgrade LangGraph's PostgreSQL checkpoint schema."""

import asyncio
import logging

from app.graphs.checkpoint_store import open_checkpoint_store


logger = logging.getLogger(__name__)


async def main() -> None:

    logger.info("Initializing LangGraph checkpoint schema")

    async with open_checkpoint_store() as checkpointer:

        await checkpointer.setup()

        logger.info("LangGraph checkpoint schema initialized")

    logger.info("Checkpoint initialization completed successfully")


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    asyncio.run(main())
