import asyncio

from viam.module.module import Module

from models.generic_service import GenericService  # noqa: F401
from models.sensor import Sensor  # noqa: F401
from models.simjam_test import SimJamTest  # noqa: F401

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
