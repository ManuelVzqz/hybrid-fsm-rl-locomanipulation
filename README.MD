# Hybrid Skill-Based Hierarchical Control for Loco-Manipulation

Repositorio asociado al trabajo:

**"Hybrid skill-based hierarchical control for material handling by quadruped robot teams in flexible manufacturing systems"**

Este proyecto contiene la implementación de simulación, entrenamiento y ejecución de una arquitectura jerárquica híbrida para el manejo autónomo de materiales mediante robots cuadrúpedos equipados con brazos robóticos.

La propuesta combina una **Máquina de Estados Finitos (FSM)** determinista para la coordinación de alto nivel con **políticas de Reinforcement Learning (RL)** especializadas para locomoción, agarre y colocación. En escenarios cooperativos, la arquitectura se extiende a **Multi-Agent Reinforcement Learning (MARL)** mediante **Independent PPO (IPPO)**.

El objetivo general es abordar tareas de manipulación y transporte de materiales en entornos de manufactura flexible, evitando tanto los esquemas de automatización rígida como las arquitecturas monolíticas de aprendizaje extremo a extremo.

---

## 1. Descripción general

El sistema considera robots móviles cuadrúpedos equipados con un manipulador Kinova Jaco2. La operación se divide en habilidades especializadas que posteriormente son compuestas mediante una arquitectura jerárquica.

La arquitectura se organiza en dos niveles principales:

```text
                         ┌─────────────────────────────┐
                         │      FSM Orchestrator       │
                         │       Nivel superior        │
                         └──────────────┬──────────────┘
                                        │
                         Activación de habilidades
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
              ▼                         ▼                         ▼
       ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
       │ P1          │          │ P2          │          │ P3          │
       │ Locomoción  │          │ Grasping    │          │ Placement   │
       └──────┬──────┘          └──────┬──────┘          └──────┬──────┘
              │                        │                         │
              │ Piernas                │ Brazo + gripper         │ Brazo + gripper
              │                        │                         │
              └────────────────────────┼─────────────────────────┘
                                       │
                                       ▼
                         ┌─────────────────────────────┐
                         │     Robot ANYmal C +        │
                         │       Kinova Jaco2          │
                         └─────────────────────────────┘
```

Una característica central de la arquitectura es la **composición co-activa de habilidades**. La política de locomoción permanece activa durante las fases dinámicas de manipulación, mientras que las políticas de manipulación controlan un conjunto diferente de actuadores.

En particular:

* **P1** controla los 12 grados de libertad de las piernas.
* **P2** controla los 6 grados de libertad del brazo y el gripper.
* **P3** controla los 6 grados de libertad del brazo y el gripper.
* La FSM determina qué habilidad de manipulación debe ejecutarse.
* La locomoción no se desactiva durante el agarre ni durante el transporte con carga.
* La interacción entre locomoción y manipulación se produce a través del estado físico compartido del robot.

Esta organización evita que locomoción y manipulación compitan directamente por los mismos grados de libertad y permite que cada habilidad sea entrenada de manera independiente.

---

## 2. Escenarios de operación

El trabajo considera tres niveles progresivos de complejidad.

### Nivel 1 — Loco-manipulación de un único robot

Un robot ejecuta de forma autónoma el ciclo completo:

```text
Navegar
   ↓
Aproximarse al objeto
   ↓
Preparar brazo
   ↓
Agarrar
   ↓
Transportar
   ↓
Preparar colocación
   ↓
Depositar
   ↓
Repetir
```

La interacción entre locomoción y manipulación está presente incluso en este escenario. Mientras el brazo manipula el objeto, la política P1 mantiene la estabilidad de la plataforma.

### Nivel 2 — Escalamiento de flota

Se incorporan múltiples robots que ejecutan tareas independientes en paralelo.

Cada robot dispone de una instancia de la FSM y utiliza la misma biblioteca de políticas:

```text
P1 + P2 + P3
```

Los robots no necesitan modificar las políticas entrenadas para aumentar el número de agentes.

La asignación de tareas y la interacción entre robots se resuelven mediante mecanismos de coordinación de alto nivel.

### Nivel 3 — Transporte cooperativo

Dos robots manipulan simultáneamente una carga cuyo manejo excede la capacidad de un único agente.

En este escenario, la interacción ocurre en dos escalas:

```text
Robot individual
    └── Piernas ↔ Brazo

Sistema multi-robot
    └── Robot 1 ↔ Carga ↔ Robot 2
```

La carga compartida constituye el mecanismo físico de acoplamiento entre los agentes.

Las políticas cooperativas se entrenan utilizando **Independent PPO (IPPO)**, manteniendo una ejecución descentralizada y sin requerir un crítico centralizado durante la ejecución.

---

## 3. Políticas de Reinforcement Learning

El repositorio contiene políticas especializadas para cada habilidad.

| Política | Función    | Observaciones | Acciones |
| -------- | ---------- | ------------: | -------: |
| P1       | Locomoción |            55 |       12 |
| P2       | Grasping   |            28 |        7 |
| P3       | Placement  |            22 |        7 |

Las políticas utilizan redes neuronales MLP entrenadas con PPO.

Las variantes cooperativas de P2 y P3 utilizan IPPO.

### P1 — Locomoción

P1 controla las 12 articulaciones de las piernas y aprende a ejecutar comandos de velocidad lineal y angular.

Durante el entrenamiento se consideran distintas configuraciones de brazo y cargas variables para aumentar la robustez frente a desplazamientos del centro de masa.

La observación incluye, entre otros elementos:

* velocidades lineales y angulares de la base;
* gravedad proyectada;
* comandos de movimiento;
* posiciones y velocidades articulares de las piernas;
* acción previa;
* configuración relativa del brazo.

Una característica relevante es que P1 **observa el estado del brazo aunque no lo controla directamente**. Esto permite que la política de locomoción adapte el comportamiento de las piernas a las variaciones de configuración y carga del manipulador.

### P2 — Grasping

P2 controla el brazo y el gripper para aproximarse al objeto, alinearse con él y realizar el agarre.

El entrenamiento utiliza posiciones y orientaciones variables del objeto para reducir la dependencia de trayectorias memorizadas.

El entorno de entrenamiento incorpora fases asociadas con:

```text
Alineación
   ↓
Agarre
   ↓
Elevación
```

### P3 — Placement

P3 controla el brazo durante el transporte final y la colocación del objeto sobre la zona de destino.

Su observación utiliza información relativa sobre:

* posición del brazo;
* velocidades articulares;
* estado del gripper;
* posición del objeto;
* posición objetivo;
* vector entre objeto y destino.

---

## 4. FSM y ciclo de manipulación

La Máquina de Estados Finitos actúa como orquestador determinista de las habilidades.

La implementación utiliza siete estados:

```text
S0 → Navegación hacia el objeto
S1 → Transición pre-grasp
S2 → Grasping
S3 → Transición a carry
S4 → Navegación hacia el estante
S5 → Transición pre-deposit
S6 → Placement
```

Después de una colocación exitosa:

```text
S6 → S0
```

lo que permite iniciar automáticamente un nuevo ciclo.

Las transiciones entre habilidades de manipulación no se realizan mediante saltos instantáneos de configuración. Se utilizan transiciones controladas del brazo para llevarlo desde la configuración final de una habilidad hasta la configuración esperada por la siguiente.

Esto permite mantener compatibilidad entre políticas entrenadas de forma independiente.

---

## 5. Gestión de navegación

En la arquitectura propuesta, la locomoción aprendida no calcula por sí misma la trayectoria global.

Los módulos de alto nivel generan comandos de velocidad que son entregados a P1.

La interfaz conceptual es:

```text
FSM / módulo de navegación
          │
          ▼
Comando de velocidad
          │
          ▼
      Política P1
          │
          ▼
    12 articulaciones
       de las piernas
```

Esto permite reemplazar posteriormente los módulos de navegación o planificación sin modificar la política locomotora.

En particular, el trabajo considera el conocimiento de las posiciones de los objetos y destinos a partir de información global. La percepción visual embarcada y la detección autónoma de objetos quedan fuera del alcance de esta versión.

---

## 6. Simulación

Todo el entrenamiento y validación presentado en el trabajo se realiza mediante simulación física de alta fidelidad utilizando:

| Componente           | Versión    |
| --------------------- | ---------- |
| **NVIDIA Isaac Sim** | **4.2.0**  |
| **NVIDIA Isaac Lab** | **2.0.2**  |
| Physics              | PhysX      |
| RL                   | PPO / IPPO |
| GPU simulation       | Habilitada |

### Importante: versiones reproducibles

Este proyecto utiliza **Isaac Lab 2.0.2 e Isaac Sim 4.2.0 de manera deliberada**.

Estas versiones forman parte del entorno original utilizado durante el desarrollo, entrenamiento y validación de los experimentos. Isaac Sim 4.2.0 dispone de documentación y notas de lanzamiento específicas, y determinadas configuraciones, APIs y comportamientos de Isaac Lab dependen de la versión utilizada.

Isaac Lab 2.0.2 es una versión específica del framework y contiene cambios propios en la configuración de actuadores, setters de articulaciones, renderizado y otros componentes.

**No se recomienda actualizar Isaac Sim o Isaac Lab a versiones posteriores sin realizar previamente una validación completa del proyecto.**

Cambios de versión pueden producir incompatibilidades relacionadas con:

* APIs de Isaac Lab;
* configuración de actuadores;
* comportamiento de PhysX;
* sensores;
* carga de archivos USD;
* materiales;
* parámetros de simulación;
* interfaces de los entornos RL;
* librerías de entrenamiento;
* formatos o checkpoints de modelos.

Por esta razón, las versiones indicadas deben considerarse parte de la configuración experimental del proyecto.

Isaac Sim 4.2.0 utiliza Python 3.10 en su entorno Python documentado oficialmente.

---

## 7. Assets USD

Los modelos utilizados por los entornos de simulación se encuentran dentro de:

```text
assets/
```

Los archivos `.usd` incluidos en el proyecto fueron preparados mediante un flujo de trabajo que combina **Blender** e **Isaac Sim**.

El procedimiento general fue:

```text
Modelo / geometría
       ↓
     Blender
       ↓
Exportación
       ↓
    USD
       ↓
   Isaac Sim
       ↓
Configuración física
       ↓
Validación del asset
```

Durante este proceso fue necesario adaptar y verificar los modelos para garantizar una correcta utilización dentro del entorno de simulación.

En particular, la transferencia entre herramientas puede requerir ajustes relacionados con:

* materiales;
* propiedades visuales;
* propiedades físicas;
* colisiones;
* cuerpos rígidos;
* jerarquías de prims;
* articulaciones;
* transformaciones;
* escalas;
* configuración del modelo dentro de Isaac Sim.

Los archivos USD utilizados por este repositorio deben considerarse, por lo tanto, **assets preparados específicamente para su uso en Isaac Sim**, y no simplemente modelos 3D genéricos exportados directamente desde Blender.

La estructura esperada es:

```text
assets/
├── Kinova_Manual_Final.usd
├── Kinova_Manual_Final_Flatten.usd
└── Estante_Final_Bajo.usd
```

---

## 8. Estructura del repositorio

La organización general esperada es:

```text
.
├── assets/
│   ├── Kinova_Manual_Final.usd
│   ├── Kinova_Manual_Final_Flatten.usd
│   └── Estante_Final_Bajo.usd
│
├── checkpoints/
│   ├── ...
│   └── ...
│
├── Modelos/
│   ├── locomocion/
│   │   ├── V1/
│   │   │   └── ...
│   │   │
│   │   └── V2/
│   │       └── ...
│   │
│   ├── Pickup/
│   │   └── ...
│   │
│   ├── deposito/
│   │   └── ...
│   │
│   └── maquina_de_estados/
│       └── ...
│
└── README.md
```

Los archivos de configuración utilizan rutas relativas a la raíz del repositorio.

Por ejemplo, los modelos se resuelven conceptualmente como:

```text
<raíz_del_repositorio>/assets/<modelo>.usd
```

y los checkpoints como:

```text
<raíz_del_repositorio>/checkpoints/<modelo>.pt
```

Esto evita depender de rutas absolutas correspondientes a una computadora específica.

---

## 9. Checkpoints

Los modelos entrenados se almacenan en:

```text
checkpoints/
```

Los archivos `.pt` corresponden a políticas previamente entrenadas y se utilizan para ejecutar las habilidades aprendidas sin necesidad de volver a entrenarlas.

La estructura puede organizarse, por ejemplo, de la siguiente manera:

```text
checkpoints/
├── locomocion/
├── pickup/
├── deposito/
└── cooperativo/
```

La organización concreta de los checkpoints puede variar según la versión o experimento.

Los archivos `.pt` deben mantenerse asociados a la configuración y arquitectura con la que fueron entrenados. Cambiar dimensiones de observación, dimensiones de acción, arquitectura de red o preprocesamiento puede impedir su utilización directa.

---

## 10. Instalación

Debido a la antigüedad de las versiones utilizadas, se recomienda preparar un entorno aislado antes de ejecutar el proyecto.

La documentación oficial de Isaac Sim 4.2.0 contempla tanto instalaciones mediante el entorno de Isaac Sim como instalaciones basadas en Python, y utiliza Python 3.10 para esta versión.

Una instalación típica debe respetar, como mínimo, la siguiente combinación:

```text
Python
  │
  ├── Isaac Sim 4.2.0
  │
  └── Isaac Lab 2.0.2
          │
          └── Proyecto
```

Para Isaac Lab, el repositorio correspondiente debe ser fijado a la versión:

```text
v2.0.2
```

La instalación de los componentes del proyecto de Isaac Lab se realiza mediante el mecanismo de instalación proporcionado por el propio framework. La sintaxis depende del sistema operativo.

En Windows:

```text
isaaclab.bat --install
```

En Linux:

```text
./isaaclab.sh --install
```

Es importante ejecutar estas operaciones dentro del entorno Python/Conda correspondiente. Problemas de entorno activo y selección incorrecta del intérprete son una fuente conocida de errores durante la instalación.

---

## 11. Ejecución

Los scripts de entrenamiento y ejecución se encuentran dentro de `Modelos/`.

La forma concreta de ejecución depende del entorno o política que se desea utilizar.

Conceptualmente:

```text
Modelos/
    │
    ├── locomocion/
    │     ├── V1/
    │     └── V2/
    │
    ├── Pickup/
    │
    ├── deposito/
    │
    └── maquina_de_estados/
```

Los entornos individuales pueden ejecutarse para:

```text
Entrenamiento
    ↓
Evaluación
    ↓
Carga de checkpoint
    ↓
Ejecución de la habilidad
```

La arquitectura completa combina posteriormente los módulos individuales mediante la FSM.

---

## 12. Entrenamiento

Las políticas de locomoción y manipulación se entrenan de manera independiente antes de ser integradas.

El flujo general es:

```text
                ┌───────────────────┐
                │ Entrenar P1       │
                │ Locomoción        │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Entrenar P2       │
                │ Grasping          │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Entrenar P3       │
                │ Placement         │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Integrar mediante │
                │ FSM               │
                └─────────┬─────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Validar ciclo     │
                │ completo          │
                └───────────────────┘
```

Para los escenarios cooperativos:

```text
P1
│
├── P2_coop ── IPPO
│
└── P3_coop ── IPPO
```

El entrenamiento masivamente paralelo se beneficia de la capacidad de Isaac Sim e Isaac Lab para ejecutar numerosos entornos simultáneamente. Isaac Sim 4.2.0 incorporó mejoras de rendimiento relacionadas con clonación, inicialización y domain randomization, además de soporte para entornos multi-agent en Isaac Lab.

---

## 13. Randomización y robustez

La robustez de las políticas se favorece mediante variación de las condiciones iniciales y de determinados parámetros físicos.

Para locomoción se considera, entre otros factores:

```text
Configuración del brazo
        +
Variación de masa
        +
Carga en el gripper
        +
Comandos de movimiento
        ↓
Entrenamiento de P1
```

Esto obliga a la política a aprender un comportamiento de estabilización que no dependa de una única configuración estática.

En los escenarios de manipulación, también se utilizan diferentes posiciones y orientaciones iniciales de los objetos.

---

## 14. Dependencias conceptuales

El proyecto se basa en los siguientes componentes principales:

| Componente       | Función                                          |
| ---------------- | ------------------------------------------------ |
| NVIDIA Isaac Sim | Simulación física y visual                       |
| NVIDIA Isaac Lab | Entornos RL y herramientas de simulación         |
| PyTorch          | Redes neuronales y operaciones tensoriales       |
| Gymnasium        | Interfaz de entornos RL                          |
| SKRL             | Entrenamiento de políticas PPO/IPPO              |
| PhysX            | Simulación física                                |
| Blender          | Preparación y procesamiento de modelos 3D        |
| USD              | Representación de assets utilizados en Isaac Sim |

---

## 15. Consideraciones sobre compatibilidad

### Isaac Sim / Isaac Lab

No debe asumirse compatibilidad automática con versiones modernas.

Una versión posterior de Isaac Sim o Isaac Lab puede modificar APIs, comportamientos de simulación o estructuras internas utilizadas por los entornos.

Por ejemplo, las versiones posteriores de Isaac Lab introdujeron cambios importantes en APIs y compatibilidad con versiones más recientes de Isaac Sim. La propia serie 2.x documenta diferencias entre versiones y actualmente existen ramas posteriores que utilizan versiones mucho más recientes del simulador.

Por este motivo:

> **Para reproducir los resultados del artículo, se recomienda utilizar exactamente Isaac Lab 2.0.2 e Isaac Sim 4.2.0.**

### Assets USD

Los `.usd` incluidos en el repositorio fueron preparados específicamente para este entorno.

Actualizar el simulador puede requerir volver a comprobar:

```text
Escala
Materiales
Colisiones
Articulaciones
Rigid bodies
Propiedades físicas
Referencias internas
Jerarquía USD
```

### Checkpoints

Las políticas `.pt` están asociadas a determinadas arquitecturas y espacios de observación/acción.

Una modificación del entorno que cambie estas dimensiones puede hacer que un checkpoint deje de ser directamente compatible.

---

## 16. Reproducibilidad

Para reproducir los experimentos se recomienda fijar:

```text
Isaac Sim        = 4.2.0
Isaac Lab        = 2.0.2
Python           = 3.10
```

y mantener constantes, en la medida de lo posible:

* configuración del entorno;
* número de entornos paralelos;
* parámetros de simulación;
* arquitectura de las redes;
* hiperparámetros PPO/IPPO;
* semillas aleatorias;
* checkpoints;
* assets USD.

También se recomienda no sustituir los assets originales por versiones exportadas nuevamente desde Blender sin realizar una nueva validación física.

---

## 17. Relación con el artículo

Este repositorio constituye la implementación experimental asociada al artículo:

**Hybrid skill-based hierarchical control for material handling by quadruped robot teams in flexible manufacturing systems**

El proyecto implementa los principales elementos descritos en el trabajo:

```text
               Flexible manufacturing
                        │
                        ▼
              Material handling
                        │
                        ▼
        Quadruped mobile manipulators
                        │
            ┌───────────┴───────────┐
            ▼                       ▼
      Single robot            Robot teams
            │                       │
            ▼                       ▼
        FSM + RL                FSM + RL
            │                       │
            └───────────┬───────────┘
                        ▼
               Cooperative transport
                        │
                        ▼
                    IPPO / MARL
```

La progresión experimental utilizada en el trabajo es:

```text
Nivel 1
Single-agent loco-manipulation
          ↓
Nivel 2
Independent multi-agent execution
          ↓
Nivel 3
Physically coupled cooperative transport
```

El artículo utiliza simulación de alta fidelidad como plataforma experimental y plantea la posterior evolución hacia una implementación física y un escenario sim-to-real.

---

## 18. Limitaciones

La versión actual del proyecto presenta deliberadamente algunas simplificaciones.

La localización de objetos y destinos se considera conocida durante la ejecución, por lo que la percepción visual embarcada no forma parte del problema principal estudiado.

Asimismo, el trabajo se centra en el control y la coordinación física de los robots, mientras que problemas de mayor nivel como planificación industrial completa, scheduling global o reconfiguración automática de una planta quedan fuera del alcance inmediato de esta implementación.

La validación realizada corresponde al entorno simulado y no debe interpretarse como una validación experimental en hardware real.

---

## 19. Recomendaciones para usuarios

Para reproducir el proyecto se recomienda:

1. Utilizar las versiones de software indicadas en este README.
2. Mantener los archivos `.usd` dentro de `assets/`.
3. Mantener los checkpoints `.pt` dentro de `checkpoints/`.
4. No utilizar rutas absolutas específicas de una computadora.
5. Verificar que el Python utilizado por Isaac Lab corresponde al entorno correcto.
6. Evitar actualizar Isaac Sim o Isaac Lab antes de verificar compatibilidad.
7. Mantener los assets USD originales utilizados durante los experimentos.
8. Asociar cada checkpoint con la configuración del entorno correspondiente.

---

## 20. Estado del proyecto

El repositorio contiene los componentes necesarios para reproducir la arquitectura de control propuesta en simulación:

```text
[✓] Modelo cuadrúpedo + manipulador
[✓] Entornos Isaac Lab
[✓] Política de locomoción
[✓] Política de grasping
[✓] Política de placement
[✓] FSM de alto nivel
[✓] Ejecución de tareas secuenciales
[✓] Escenario multi-robot
[✓] Cooperación física mediante payload
[✓] Entrenamiento PPO
[✓] Entrenamiento IPPO
[✓] Assets USD
[✓] Checkpoints de políticas
```

El objetivo principal del repositorio es servir como base reproducible para el estudio de **control jerárquico basado en habilidades, loco-manipulación y transporte cooperativo mediante equipos de robots cuadrúpedos en sistemas de manufactura flexible**.

---

## 21. Referencias

El proyecto utiliza principalmente las siguientes tecnologías:

* NVIDIA Isaac Sim 4.2.0. La documentación oficial de esta versión se encuentra archivada y contiene las notas de lanzamiento y documentación específica de la versión.
* NVIDIA Isaac Lab 2.0.2. La versión 2.0.2 corresponde a una versión específica del proyecto Isaac Lab y debe fijarse para reproducir el entorno experimental original.
* NVIDIA Isaac Sim Python 4.2.0. La documentación oficial proporciona el procedimiento de instalación mediante Python y especifica el uso de Python 3.10 para esta generación del simulador.

---

## Licencia y uso

La licencia, condiciones de redistribución y utilización de los assets y checkpoints deben consultarse en los archivos correspondientes del repositorio.

Los usuarios que redistribuyan o modifiquen este proyecto deberían conservar la información sobre las versiones de software y la procedencia de los assets para mantener la trazabilidad de los experimentos.
