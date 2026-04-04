"""Facet registry endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.schemas import FacetOut
from db.models import Facet

router = APIRouter(tags=["facets"])


@router.get("/facets", response_model=list[FacetOut])
def list_facets(
    db: Session = Depends(get_db),
    domain: Optional[str] = None,
    scorability: Optional[str] = None,
) -> list[Facet]:
    stmt = select(Facet).order_by(Facet.batch_group, Facet.facet_id)
    if domain:
        stmt = stmt.where(Facet.domain == domain)
    if scorability:
        stmt = stmt.where(Facet.scorability == scorability)
    return list(db.scalars(stmt).all())


@router.get("/facets/{facet_id}", response_model=FacetOut)
def get_facet(facet_id: str, db: Session = Depends(get_db)) -> Facet:
    row = db.get(Facet, facet_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Facet {facet_id!r} not found")
    return row
