```mermaid
flowchart LR
    User([User])
    CLI["ewg30lite.cli<br/>ewg30-lite"]

    User --> CLI

    subgraph Workbook["Excel workbook handling"]
        Template["template command"]
        TemplateBuilder["io_excel.build_template"]
        BatchTemplateBuilder["batch.build_batch_template"]
        InputXlsx[("Input .xlsx<br/>Waste_Vector + Settings")]
        Reader["batch.read_batch_template<br/>validation + parsing"]
        SingleOrBatch{"One or many<br/>waste vectors?"}
        SingleWriter["io_excel.write_output<br/>single SLSQP workbook"]
        BatchWriter["batch.write_batch_output<br/>batch or APOPT workbook"]
        OutputXlsx[("Result .xlsx")]

        Template -->|one waste| TemplateBuilder
        Template -->|multiple wastes| BatchTemplateBuilder
        TemplateBuilder --> InputXlsx
        BatchTemplateBuilder --> InputXlsx
        InputXlsx --> Reader
        Reader --> SingleOrBatch
        SingleWriter --> OutputXlsx
        BatchWriter --> OutputXlsx
    end

    CLI -->|template| Template
    CLI -->|run input.xlsx| Reader

    SingleOrBatch -->|one| SingleRun["_run_single"]
    SingleOrBatch -->|many| BatchRun["_run_batch<br/>batch.solve_batch"]
    SingleRun --> EngineChoice{"Selected engine"}
    BatchRun --> EngineChoice
    SingleRun --> OutputMode{"Choose writer from run type + engine"}
    BatchRun --> OutputMode
    EngineChoice --> OutputMode
    Recipe --> OutputMode
    OutputMode -->|single SLSQP| SingleWriter
    OutputMode -->|batch or APOPT| BatchWriter

    subgraph EngineCore["Formulation engine"]
        SLSQP["ewg.optimize.formulate<br/>SciPy SLSQP"]
        APOPT["ewg.solve_apopt<br/>optional GEKKO / APOPT"]
        GEKKO["optimize_gekko + solve_pyomo<br/>compile local model"]
        Mix["Build waste + GFC oxide mix"]
        GFC["ewg.gfc<br/>GFC recipes + oxide yields"]
        Margins["ewg.tensor_backend<br/>constraint margins + Jacobian"]
        Properties["ewg.properties<br/>glass models, Upred, constraints"]
        Models[("ewg/data/ewg30/*.json<br/>models, covariance, limits, examples")]
        Recipe["Glass composition +<br/>loading + GFC recipe + evaluation"]

        SLSQP --> Mix
        APOPT -. reference seed .-> SLSQP
        APOPT --> GEKKO
        GEKKO --> Mix
        GFC --> Mix
        SLSQP --> Margins
        Margins --> Properties
        SLSQP --> Properties
        APOPT --> Properties
        Mix --> Properties
        Models --> Properties
        Properties --> Recipe
    end

    EngineChoice -->|slsqp| SLSQP
    EngineChoice -->|apopt| APOPT
    SingleRun -->|summary| Terminal([Terminal summary])
    BatchRun -->|progress + summary| Terminal
```
