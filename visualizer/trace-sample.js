// Generated from examples/shared-input-trace.json; keep in sync with engine fixture.
function sampleTrace() { return {
  "schema_version": 1,
  "root": "n4",
  "nodes": [
    {
      "id": "n0",
      "label": "x",
      "data": 2.0,
      "grad": 64.0,
      "op": ""
    },
    {
      "id": "n1",
      "label": "y",
      "data": 3.0,
      "grad": 32.0,
      "op": ""
    },
    {
      "id": "n2",
      "label": "product",
      "data": 6.0,
      "grad": 16.0,
      "op": "*"
    },
    {
      "id": "n3",
      "label": "sum",
      "data": 8.0,
      "grad": 16.0,
      "op": "+"
    },
    {
      "id": "n4",
      "label": "result",
      "data": 64.0,
      "grad": 1.0,
      "op": "**2"
    }
  ],
  "edges": [
    {
      "from": "n0",
      "to": "n2",
      "operand": 0
    },
    {
      "from": "n1",
      "to": "n2",
      "operand": 1
    },
    {
      "from": "n2",
      "to": "n3",
      "operand": 0
    },
    {
      "from": "n0",
      "to": "n3",
      "operand": 1
    },
    {
      "from": "n3",
      "to": "n4",
      "operand": 0
    }
  ],
  "forward": [
    "n0",
    "n1",
    "n2",
    "n3",
    "n4"
  ],
  "seed": {
    "node": "n4",
    "gradient": 1.0
  },
  "reverse": [
    {
      "node": "n4",
      "upstream_gradient": 1.0,
      "contributions": [
        {
          "operand": 0,
          "to": "n3",
          "local_derivative": 16.0,
          "contribution": 16.0,
          "before": 0.0,
          "after": 16.0
        }
      ]
    },
    {
      "node": "n3",
      "upstream_gradient": 16.0,
      "contributions": [
        {
          "operand": 0,
          "to": "n2",
          "local_derivative": 1.0,
          "contribution": 16.0,
          "before": 0.0,
          "after": 16.0
        },
        {
          "operand": 1,
          "to": "n0",
          "local_derivative": 1.0,
          "contribution": 16.0,
          "before": 0.0,
          "after": 16.0
        }
      ]
    },
    {
      "node": "n2",
      "upstream_gradient": 16.0,
      "contributions": [
        {
          "operand": 0,
          "to": "n0",
          "local_derivative": 3.0,
          "contribution": 48.0,
          "before": 16.0,
          "after": 64.0
        },
        {
          "operand": 1,
          "to": "n1",
          "local_derivative": 2.0,
          "contribution": 32.0,
          "before": 0.0,
          "after": 32.0
        }
      ]
    },
    {
      "node": "n1",
      "upstream_gradient": 32.0,
      "contributions": []
    },
    {
      "node": "n0",
      "upstream_gradient": 64.0,
      "contributions": []
    }
  ]
}; }
