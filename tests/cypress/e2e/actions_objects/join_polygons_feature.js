// Copyright (C) 2026 CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

/// <reference types="cypress" />

import { taskName, labelName } from '../../support/const';
import { getShapeCoord } from '../../support/utils.cy';
import { translatePoint } from '../../support/utils';

const EXPECTED_JOIN_ERROR =
    'Cannot join: not enough valid polygons (need at least 2 non-self-intersecting polygons)';

context('Join polygons feature', { scrollBehavior: false }, () => {
    /**
     * Joins multiple polygon shapes together using positions relative to each bounding box (0–1).
     * @param {{objectId: string, position: {x: number, y: number}}[]} shapes
     * @returns {void}
     */
    function joinShapes(shapes) {
        // The sidebar moves the controls that do not fit its height into the extra
        // controls popover. With an "any" label every draw control is shown, and the
        // join control ends up there: mounted, but hidden until the popover is opened.
        cy.get('.cvat-join-control').should('exist').then(($control) => {
            if (!$control.is(':visible')) {
                cy.get('.cvat-extra-controls-control').click();
            }
        });
        cy.get('.cvat-join-control').should('be.visible').click();
        cy.get('.cvat-join-control').should('have.class', 'cvat-active-canvas-control');
        for (const shape of shapes) {
            // A position keyword is a point on the bounding box, which is not
            // necessarily on the shape, and an edge midpoint is hit or missed by a
            // fraction of a pixel. Click a fraction of the box instead, so every click
            // names a point inside its own shape and outside the other one.
            cy.get(shape.objectId).then(($shape) => {
                const { width, height } = $shape[0].getBoundingClientRect();
                cy.wrap($shape).click(width * shape.position.x, height * shape.position.y);
            });
            // A click that misses the shape lands on empty canvas and clears the whole
            // selection, so `j` then does nothing at all: no join, no error, no
            // notification. The test used to sit waiting on a notification that was
            // never coming, fail, and wedge the shard. Fail here instead, where the
            // cause is legible.
            cy.get(shape.objectId).should('have.class', 'cvat_canvas_shape_selection');
        }
        cy.realPress('j');
    }

    function checkMergeSuccess() {
        cy.get('#cvat_canvas_shape_3').should('exist').and('be.visible');
        cy.get('#cvat_canvas_shape_1').should('not.exist');
        cy.get('#cvat_canvas_shape_2').should('not.exist');
    }

    const firstPolygonPoints = {
        type: 'Shape',
        labelName,
        pointsMap: [
            { x: 400, y: 200 },
            { x: 600, y: 200 },
            { x: 600, y: 400 },
            { x: 400, y: 400 },
        ],
    };

    const overlapPolygonPoints = {
        ...firstPolygonPoints,
        pointsMap: firstPolygonPoints.pointsMap.map(
            (p) => translatePoint({ a: 0, b: 100 }, p)),
    };

    const includedPolygonPoints = {
        ...firstPolygonPoints,
        pointsMap: [
            // smaller square inside
            { x: 450, y: 250 },
            { x: 550, y: 250 },
            { x: 550, y: 350 },
            { x: 450, y: 350 },
        ],
    };
    const disjointedPolygonPoints = {
        ...firstPolygonPoints,
        pointsMap: firstPolygonPoints.pointsMap.map((p) => translatePoint({ a: 200, b: 200 }, p)),
    };
    const selfIntersectingPolygonPoints = {
        ...overlapPolygonPoints,
        pointsMap: [
            overlapPolygonPoints.pointsMap[0],
            overlapPolygonPoints.pointsMap[3],
            overlapPolygonPoints.pointsMap[1],
            overlapPolygonPoints.pointsMap[2],
        ],
    };

    beforeEach(() => {
        cy.prepareUserSession();
        cy.openTaskJob(taskName);
        cy.createPolygon(firstPolygonPoints);
    });
    afterEach(() => {
        cy.removeAnnotations();
    });

    it('Join overlapping polygons', () => {
        cy.createPolygon(overlapPolygonPoints);
        joinShapes([
            // non-overlapping shape parts
            { objectId: '#cvat_canvas_shape_1', position: { x: 0.5, y: 0.125 } },
            { objectId: '#cvat_canvas_shape_2', position: { x: 0.5, y: 0.875 } },
        ]);
        checkMergeSuccess();
    });

    it('Join nested polygons', () => {
        cy.createPolygon(includedPolygonPoints);
        getShapeCoord('polygon', '#cvat_canvas_shape_1').invoke('toSorted').then((coords1) => {
            joinShapes([
                { objectId: '#cvat_canvas_shape_2', position: { x: 0.5, y: 0.5 } },
                { objectId: '#cvat_canvas_shape_1', position: { x: 0.5, y: 0.875 } },
            ]);
            checkMergeSuccess();
            getShapeCoord('polygon', '#cvat_canvas_shape_3').invoke('toSorted')
                .should('deep.equal', coords1);
        });
    });

    it('Joining disjointed polygons results in same polygons. Notification appears', () => {
        cy.createPolygon(disjointedPolygonPoints);
        getShapeCoord('polygon', '#cvat_canvas_shape_1').invoke('toSorted').then((coords1) => {
            getShapeCoord('polygon', '#cvat_canvas_shape_2').invoke('toSorted').then((coords2) => {
                joinShapes([
                    { objectId: '#cvat_canvas_shape_2', position: { x: 0.5, y: 0.5 } },
                    { objectId: '#cvat_canvas_shape_1', position: { x: 0.5, y: 0.5 } },
                ]);
                cy.get('.cvat-notification-warning-canvas')
                    .should('exist').and('be.visible')
                    .and('contain', 'Merge resulted in 2 separate polygons.');
                cy.closeNotification('.cvat-notification-warning-canvas');
                cy.get('#cvat_canvas_shape_1').should('not.exist');
                cy.get('#cvat_canvas_shape_2').should('not.exist');
                getShapeCoord('polygon', '#cvat_canvas_shape_3').invoke('toSorted')
                    .should('deep.equal', coords1);
                getShapeCoord('polygon', '#cvat_canvas_shape_4').invoke('toSorted')
                    .should('deep.equal', coords2);
            });
        });
    });

    it('Joining a self-intersected polygon throws an exception', () => {
        let caught = null;
        cy.on('uncaught:exception', (err) => {
            // Only the expected error is suppressed; anything else still fails the test,
            // and cannot overwrite the error this test is about.
            if (err.message.includes(EXPECTED_JOIN_ERROR)) {
                caught = err;
                return false;
            }
            return true;
        });
        cy.createPolygon(selfIntersectingPolygonPoints);
        joinShapes([
            { objectId: '#cvat_canvas_shape_1', position: { x: 0.5, y: 0.125 } },
            // The self-intersecting outline is a bowtie: two lobes meeting at the
            // centre. This point is inside the right lobe, below the first polygon,
            // so the click cannot land on either boundary.
            { objectId: '#cvat_canvas_shape_2', position: { x: 0.875, y: 0.8 } },
        ]);
        cy.get('.cvat-notification-notice-canvas-error-occurred')
            .should('exist').and('be.visible');
        cy.closeNotification('.cvat-notification-notice-canvas-error-occurred');
        cy.get('.cvat-notification-warning-canvas')
            .should('exist').and('be.visible')
            .and('contain', '1 self-intersecting polygon excluded from merge');
        cy.closeNotification('.cvat-notification-warning-canvas');
        cy.get('#cvat_canvas_shape_1').should('exist');
        cy.get('#cvat_canvas_shape_2').should('exist');
        cy.then(() => {
            expect(caught, 'expected the join to raise an uncaught exception').to.not.be.null;
            expect(caught.message).to.contain(EXPECTED_JOIN_ERROR);
        });
    });
});
